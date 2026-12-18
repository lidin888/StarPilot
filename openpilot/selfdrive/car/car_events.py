import threading

from openpilot.cereal import log
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from opendbc.car.structs import car
from opendbc.car import DT_CTRL, structs
from opendbc.car.car_helpers import interfaces
from opendbc.car.interfaces import MAX_CTRL_SPEED
from opendbc.car.toyota.values import ToyotaFlags
from opendbc.car.toyota.pedal import supports_standstill_resume

from openpilot.selfdrive.selfdrived.events import Events
from openpilot.starpilot.car.events import event_rules, unsupported_gear
from openpilot.starpilot.car.ford.aol import stock_conventional_cruise_supported

ButtonType = structs.CarState.ButtonEvent.Type
GearShifter = structs.CarState.GearShifter
EventName = log.OnroadEvent.EventName
NetworkLocation = structs.CarParams.NetworkLocation

# P 挡按键关机用哪个键：这些品牌 carstate 有 ButtonType.cancel（方向盘取消键），
# 其余有按键事件的品牌（丰田/日产/福特/克莱斯勒/马自达）只有车距键 gapAdjustCruise；
_CANCEL_KEY_BRANDS = frozenset({'gm', 'honda', 'hyundai', 'volkswagen'})

# P 挡按键关机的开关参数（默认关闭；关闭时该功能零行为）
_PARK_GEAR_SHUTDOWN_PARAM = "ParkGearShutdownButton"


def _select_poweroff_button(brand: str) -> tuple[int, str]:
  """P 挡按键关机的触发键及日志名：有取消键用取消键，否则用车距键。"""
  if brand in _CANCEL_KEY_BRANDS:
    return ButtonType.cancel, "cancel"
  return ButtonType.gapAdjustCruise, "distance"


def _run_poweroff() -> None:
  """后台执行关机命令。任何异常都不允许抛回调用方（关机路径上不能再引入崩溃）。"""
  try:
    # 延迟导入，避免 card/selfdrived 实时进程启动路径加载硬件层
    from openpilot.common.hardware import HARDWARE
    # power_off_now()：立即断电专用入口（PC 上 shutdown() 是空实现，设置页关机按钮只停 OP）
    HARDWARE.power_off_now()
  except Exception:
    cloudlog.exception("park gear poweroff: power_off_now failed")


class CarEvents:
  def __init__(self, CP: structs.CarParams):
    self.CP = CP
    self.event_rules = event_rules(CP)
    self.toyota_pedal_resume = supports_standstill_resume(CP)

    from opendbc.car.gm.values import is_volt_cc_profile
    self.volt_cc_profile = CP.brand == "gm" and is_volt_cc_profile(CP)
    self.steering_unpressed = 0
    self.low_speed_alert = False
    self.no_steer_warning = False
    self.silent_steer_warning = True
    # P 挡按键关机（开关 _PARK_GEAR_SHUTDOWN_PARAM，默认关闭）
    self._params = Params()
    self._park_poweroff_triggered = False
    self._poweroff_button_type, self._poweroff_button_name = _select_poweroff_button(self.CP.brand)
    self.leapmotor_cancel = None
    if CP.brand == 'leapmotor':
      from openpilot.starpilot.car.leapmotor.events import CarCancel
      self.leapmotor_cancel = CarCancel()

  def update(self, CS: car.CarState, CS_prev: car.CarState, CC: car.CarControl):
    if self.CP.brand in ('body', 'mock'):
      return Events(self.event_rules)

    events = self.create_common_events(CS, CS_prev)

    if self.CP.brand == 'chrysler':
      # Low speed steer alert hysteresis logic
      if self.CP.minSteerSpeed > 0. and CS.vEgo < (self.CP.minSteerSpeed + 0.5):
        self.low_speed_alert = True
      elif CS.vEgo > (self.CP.minSteerSpeed + 1.):
        self.low_speed_alert = False
      if self.low_speed_alert:
        events.add(EventName.belowSteerSpeed)

    elif self.CP.brand == 'honda':
      if self.CP.pcmCruise and CS.vEgo < self.CP.minEnableSpeed:
        events.add(EventName.belowEngageSpeed)

      if self.CP.pcmCruise:
        # we engage when pcm is active (rising edge)
        if CS.cruiseState.enabled and not CS_prev.cruiseState.enabled:
          events.add(EventName.pcmEnable)
        elif not CS.cruiseState.enabled and (CC.actuators.accel >= 0. or not self.CP.openpilotLongitudinalControl):
          # it can happen that car cruise disables while comma system is enabled: need to
          # keep braking if needed or if the speed is very low
          if CS.vEgo < self.CP.minEnableSpeed + 2.:
            # non loud alert if cruise disables below 25mph as expected (+ a little margin)
            events.add(EventName.speedTooLow)
          else:
            events.add(EventName.cruiseDisabled)
      if self.CP.minEnableSpeed > 0 and CS.vEgo < 0.001:
        events.add(EventName.manualRestart)

    elif self.CP.brand == 'toyota':
      # TODO: when we check for unexpected disengagement, check gear not S1, S2, S3
      if self.CP.openpilotLongitudinalControl:
        # Only can leave standstill when planner wants to move
        pedal_resuming = (self.toyota_pedal_resume and CC.longActive and CC.cruiseControl.resume and CC.actuators.accel > 0 and
                          CS.canValid and not CS.canTimeout and not CS.accFaulted and not CS.stockAeb and not CS.gasPressed)
        if (not self.CP.autoResumeSng and not pedal_resuming and CS.standstill and CS.cruiseState.standstill and not CS.brakePressed and
            (CC.cruiseControl.resume or self.CP.flags & ToyotaFlags.HYBRID.value)):
          events.add(EventName.resumeRequired)
        if CS.vEgo < self.CP.minEnableSpeed:
          events.add(EventName.belowEngageSpeed)
          if CC.actuators.accel > 0.3:
            # some margin on the actuator to not false trigger cancellation while stopping
            events.add(EventName.speedTooLow)
          if CS.vEgo < 0.001:
            # while in standstill, send a user alert
            events.add(EventName.manualRestart)

    elif self.CP.brand == 'gm':
      if self.volt_cc_profile:
        # Conventional LONG requires the car's cruise acknowledgment. MAIN alone
        # still arms independent steering and cannot create a LONG engagement.
        if (CS.canValid and not CS.canTimeout and CS.cruiseState.available and CS.cruiseState.enabled and
            (CS.buttonEnable or not CS_prev.cruiseState.enabled)):
          events.add(EventName.buttonEnable)
      # Enabling at a standstill with brake is allowed
      # TODO: verify 17 Volt can enable for the first time at a stop and allow for all GMs
      # Zero permits standstill, including a filtered-speed undershoot below zero.
      if self.CP.minEnableSpeed > 0. and CS.vEgo < self.CP.minEnableSpeed and not (CS.standstill and CS.brakePressed and
                                                   self.CP.networkLocation == NetworkLocation.fwdCamera):
        events.add(EventName.belowEngageSpeed)
      if CS.cruiseState.standstill:
        events.add(EventName.resumeRequired)

    elif self.CP.brand == 'volkswagen':
      if self.CP.openpilotLongitudinalControl:
        if CS.vEgo < self.CP.minEnableSpeed + 0.5:
          events.add(EventName.belowEngageSpeed)
        if CC.enabled and CS.vEgo < self.CP.minEnableSpeed:
          events.add(EventName.speedTooLow)

      # TODO: this needs to be implemented generically in carState struct
      # if CC.eps_timer_soft_disable_alert:
      #   events.add(EventName.steerTimeLimit)

    elif self.CP.brand == 'leapmotor':
      if self.leapmotor_cancel is not None and self.leapmotor_cancel.update(CS, CS_prev):
        from openpilot.starpilot.car.leapmotor.events import announce
        announce(events)

    return events


  def _maybe_park_gear_poweroff(self, CS: structs.CarState) -> bool:
    """P 挡时按方向盘按键关闭车机（PC 一键关机）。"""
    if self._park_poweroff_triggered or CS.gearShifter != GearShifter.park or CS.vEgo > 0.5:
      return False
    try:
      if not self._params.get_bool(_PARK_GEAR_SHUTDOWN_PARAM):
        return False
    except Exception:
      # 参数读失败按"开关关闭"处理：宁可不关机，也不能误关机
      cloudlog.exception("park gear poweroff: failed to read toggle")
      return False

    self._park_poweroff_triggered = True
    try:
      cloudlog.warning(f"park gear + {self._poweroff_button_name} button: shutting down device")
      self._params.put_bool("DoShutdown", True)
      threading.Thread(target=_run_poweroff, daemon=True, name="park_gear_poweroff").start()
    except Exception:
      cloudlog.exception("park gear poweroff: failed to start shutdown")
      self._park_poweroff_triggered = False
    return True

  def create_common_events(self, CS: structs.CarState, CS_prev: car.CarState):
    events = Events(self.event_rules)

    CI = interfaces[self.CP.carFingerprint]
    # TODO: cleanup the honda-specific logic
    pcm_enable = self.CP.pcmCruise and self.CP.brand != 'honda'
    # TODO: on some hyundai cars, the cancel button is also the pause/resume button,
    # so only use it for cancel when running openpilot longitudinal
    allow_button_cancel = self.CP.brand != 'hyundai'

    if CS.doorOpen:
      events.add(EventName.doorOpen)
    if CS.seatbeltUnlatched:
      events.add(EventName.seatbeltNotLatched)
    if ((CS.gearShifter != GearShifter.drive and CS.gearShifter not in CI.DRIVABLE_GEARS) or
        unsupported_gear(self.CP, CS.gearShifter, regen_braking=CS.regenBraking)):
      events.add(EventName.wrongGear)
    if CS.gearShifter == GearShifter.reverse:
      events.add(EventName.reverseGear)
    if not CS.cruiseState.available:
      events.add(EventName.wrongCarMode)
    if CS.espDisabled:
      events.add(EventName.espDisabled)
    if CS.espActive:
      events.add(EventName.espActive)
    if CS.stockFcw:
      events.add(EventName.stockFcw)
    if CS.stockAeb:
      events.add(EventName.stockAeb)
    if CS.stockLkas:
      events.add(EventName.stockLkas)
    if CS.vEgo > MAX_CTRL_SPEED:
      events.add(EventName.speedTooHigh)
    if CS.cruiseState.nonAdaptive and not stock_conventional_cruise_supported(self.CP):
      events.add(EventName.wrongCruiseMode)
    if CS.brakeHoldActive and self.CP.openpilotLongitudinalControl:
      events.add(EventName.brakeHold)
    if CS.parkingBrake:
      events.add(EventName.parkBrake)
    if CS.accFaulted:
      events.add(EventName.accFaulted)
    if CS.carNotReady:
      events.add(EventName.carNotReady)
    if CS.steeringPressed:
      events.add(EventName.steerOverride)
    if CS.steeringDisengage and not CS_prev.steeringDisengage:
      events.add(EventName.steerDisengage)
    if CS.brakePressed and CS.standstill:
      events.add(EventName.preEnableStandstill)
    if CS.gasPressed:
      events.add(EventName.gasPressedOverride)
    if CS.vehicleSensorsInvalid:
      events.add(EventName.vehicleSensorsInvalid)
    if CS.invalidLkasSetting:
      events.add(EventName.invalidLkasSetting)
    if CS.lowSpeedAlert:
      events.add(EventName.belowSteerSpeed)
    if CS.buttonEnable and not self.volt_cc_profile:
      events.add(EventName.buttonEnable)

    # Handle cancel button presses
    for b in CS.buttonEvents:
      # P 挡按键关机（移植自 v9-byd），不受下面 cancel 过滤条件影响；只认按下沿，
      # 否则「按住按键 → 挂进 P → 松开」的松开沿也会满足 P 挡而误关机。
      if b.type == self._poweroff_button_type and b.pressed:
        self._maybe_park_gear_poweroff(CS)
      # Disable on rising and falling edge of cancel for both stock and OP long
      # TODO: only check the cancel button with openpilot longitudinal on all brands to match panda safety
      from opendbc.car.gm.cancel_remap import enabled as gm_cancel_remap_enabled
      if b.type == ButtonType.cancel and not gm_cancel_remap_enabled(self.CP) and (allow_button_cancel or not self.CP.pcmCruise):
        events.add(EventName.buttonCancel)

    # Handle permanent and temporary steering faults
    self.steering_unpressed = 0 if CS.steeringPressed else self.steering_unpressed + 1
    if CS.steerFaultTemporary:
      if CS.steeringPressed and (not CS_prev.steerFaultTemporary or self.no_steer_warning):
        self.no_steer_warning = True
      else:
        self.no_steer_warning = False

        # if the user overrode recently, show a less harsh alert
        if self.silent_steer_warning or CS.standstill or self.steering_unpressed < int(1.5 / DT_CTRL):
          self.silent_steer_warning = True
          events.add(EventName.steerTempUnavailableSilent)
        else:
          events.add(EventName.steerTempUnavailable)
    else:
      self.no_steer_warning = False
      self.silent_steer_warning = False
    if CS.steerFaultPermanent:
      events.add(EventName.steerUnavailable)

    # we engage when pcm is active (rising edge)
    # enabling can optionally be blocked by the car interface
    if pcm_enable:
      if CS.cruiseState.enabled and not CS_prev.cruiseState.enabled and not CS.blockPcmEnable:
        events.add(EventName.pcmEnable)
      elif not CS.cruiseState.enabled:
        events.add(EventName.pcmDisable)

    return events
