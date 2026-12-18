#!/usr/bin/env python3
"""Realistic fake panda state simulator for openpilot PC simulation.

Generates pandaStates, peripheralState, and CAN messages that mimic real hardware.
ALL faults arise NATURALLY from simulated physics and driver behavior:

1. steerFaultTemporary (LKA_STATE=9/11/21/25):
   - EPS rejects torque command when rate/torque limits exceeded
   - CAN message dropout causes EPS to lose LKA command

2. steerFaultPermanent (LKA_STATE=3/17):
   - LKA_STATE=3: After prolonged temp fault (>2s), EPS enters permanent fault
   - LKA_STATE=17: Prolonged high driver torque while LKA active

3. canValid=False:
   - During startup (CAN parser hasn't seen all messages yet)
   - After CAN bus glitch (missing frames cause counter mismatch)

4. canTimeout=True (canBusMissing):
   - CAN bus goes bus-off after too many errors (rare)

5. safetyRxChecksInvalid:
   - STEER_TORQUE_SENSOR frame gap > 40ms (panda safety checker timeout)

6. accFaulted / carFaultedNonCritical:
   - ACC system faults during CAN glitch recovery
   - TEMP_ACC_FAULTED during startup/transition

7. espDisabled:
   - Driver toggles VSC/TRAC off (occasional)

8. vehicleSensorsInvalid:
   - STEER_ANGLE_INITIALIZING during startup
   - After calibration loss from CAN glitch

9. doorOpen / seatbeltUnlatched / parkingBrake:
   - Startup sequence: door open 3s, seatbelt 8s, parking brake 5s

10. steeringPressed (steerOverride):
    - Driver applies torque on wheel during curves/corrections

11. controlsMismatch:
    - From safety_mismatch + safetyRxChecksInvalid combined

12. PandaState faults (relayMalfunction, interruptRateCan*, heartbeatLost):
    - Hardware-level faults from panda

13. stockAeb / stockFcw:
    - Stock safety systems triggering

Environment variables:
  FAKE_FAULT_DISABLE=1          Disable all fault conditions (perfect car)
  FAKE_PANDA_TYPE=blackPanda
  FAKE_PANDA_SAFETY_MODEL=toyota
  FAKE_PANDA_SAFETY_PARAM=73
  FAKE_PANDA_IGNITION=1
  FAKE_PANDA_HZ=10
  FAKE_CAN_ENABLED=1
  FAKE_CAN_PROFILE=toyota
  FAKE_CAN_HZ=50
  FAKE_CAN_SPEED_KPH=0
"""

import os
import signal
import time
import math
import random
from collections import deque

import openpilot.cereal.messaging as messaging
from opendbc.can.packer import CANPacker
from opendbc.can.parser import CANParser
from opendbc.car.honda.values import HondaSafetyFlags
from openpilot.selfdrive.pandad.pandad_api_impl import can_list_to_can_capnp

RUNNING = True


def handle_signal(signum, frame):
  global RUNNING
  RUNNING = False


def env_bool(name: str, default: bool) -> bool:
  value = os.getenv(name)
  if value is None:
    return default
  return value.lower() in ("1", "true", "yes", "on")


def env_float(name: str, default: float) -> float:
  try:
    return float(os.getenv(name, str(default)))
  except ValueError:
    return default


def env_int(name: str, default: int) -> int:
  try:
    return int(os.getenv(name, str(default)))
  except ValueError:
    return default


# Toyota EPS limits (from opendbc/car/toyota/values.py CarControllerParams)
STEER_MAX = 1500          # max torque command (units)
STEER_ERROR_MAX = 350     # max delta between torque cmd and EPS motor torque
STEER_DELTA_UP = 15       # max torque increase per step (~1.0s to peak)
STEER_DELTA_DOWN = 25     # max torque decrease per step
STEER_THRESHOLD = 100     # abs(driver_torque) > this = steeringPressed

# EPS reaction time constants
EPS_TORQUE_DELAY = 0.04   # EPS torque response delay (seconds)
EPS_TORQUE_LAG = 0.15     # EPS torque tracking time constant (seconds)
EPS_RATE_LIMIT = 40       # EPS internal rate limit (units/step)

# LKA_STATE values (from opendbc/car/toyota/carstate.py)
# TEMP_STEER_FAULTS = (0, 9, 11, 21, 25)
# PERM_STEER_FAULTS = (3, 17)
LKA_STATE_INACTIVE = 0
LKA_STATE_STANDBY = 1
LKA_STATE_ACTIVE = 5
LKA_STATE_TEMP_FAULT_1 = 9    # message dropout (most common temp fault)
LKA_STATE_TEMP_FAULT_2 = 11   # prolonged dropout
LKA_STATE_TEMP_FAULT_3 = 21   # high rate fault
LKA_STATE_TEMP_FAULT_4 = 25   # high rate fault variant
LKA_STATE_PERM_FAULT_1 = 3    # recovery from dropout (permanent)
LKA_STATE_PERM_FAULT_2 = 17   # prolonged high driver torque (permanent)


class SimulatedDriver:
  """Models driver behavior that naturally produces real-car conditions.

  Startup: door open → close, seatbelt unlatched → latched, parking brake → release
  Driving: hands on wheel corrections, occasional VSC toggle, brake tap
  """

  def __init__(self):
    self.faults_enabled = not env_bool("FAKE_FAULT_DISABLE", False)
    self.elapsed = 0.0

    # Startup timing (seconds from ignition)
    self.door_close_time = random.uniform(2.5, 4.0)
    self.seatbelt_latch_time = random.uniform(6.0, 10.0)
    self.parking_brake_release_time = random.uniform(4.0, 7.0)

    # Driver torque on wheel (simulates hands-on corrections)
    self.driver_torque = 0.0
    self.driver_torque_target = 0.0
    self.driver_torque_change_time = 0.0

    # VSC toggle: driver occasionally presses VSC off button
    self.vsc_disabled = False
    self.next_vsc_toggle_time = random.uniform(30.0, 120.0)

    # Brake hold
    self.brake_hold_active = True  # active at startup

    # Driver distraction: occasionally both hands off wheel
    self.hands_off = False
    self.hands_off_start = 0.0
    self.next_hands_off_time = random.uniform(60.0, 180.0)
    self.hands_off_duration = 0.0

  def update(self, dt: float, current_time: float, lka_active: bool, speed_kph: float):
    self.elapsed += dt

    # === Door ===
    self.door_open = self.elapsed < self.door_close_time

    # === Seatbelt ===
    self.seatbelt_latched = self.elapsed >= self.seatbelt_latch_time

    # === Parking brake ===
    self.parking_brake = self.elapsed < self.parking_brake_release_time

    # === Brake hold ===
    # Active when stopped or just started moving
    self.brake_hold_active = speed_kph < 2.0 and not self.parking_brake

    # === Driver torque on steering wheel ===
    # Real driver makes small corrections, especially during curves
    if not self.hands_off:
      # Change torque target periodically
      if current_time - self.driver_torque_change_time > random.uniform(0.5, 2.0):
        # Higher torque when LKA is active (driver feels the tug)
        if lka_active:
          self.driver_torque_target = random.gauss(0, 80)
        else:
          self.driver_torque_target = random.gauss(0, 30)
        self.driver_torque_change_time = current_time

      # Smooth approach to target
      alpha = 1.0 - math.exp(-dt / 0.3)
      self.driver_torque += (self.driver_torque_target - self.driver_torque) * alpha
      self.driver_torque += random.gauss(0, 5)  # jitter
    else:
      # Hands off — torque decays to near zero
      self.driver_torque *= (1.0 - dt / 0.5)
      self.driver_torque += random.gauss(0, 2)  # road vibration only

    # === VSC toggle ===
    if self.faults_enabled and self.elapsed > self.next_vsc_toggle_time:
      self.vsc_disabled = not self.vsc_disabled
      self.next_vsc_toggle_time = self.elapsed + random.uniform(30.0, 180.0)
      # VSC auto-re-enables after ~10-30s (driver presses button again)
      if self.vsc_disabled:
        self.next_vsc_toggle_time = self.elapsed + random.uniform(10.0, 30.0)

    # === Hands off wheel (distraction) ===
    if self.faults_enabled:
      if not self.hands_off and self.elapsed > self.next_hands_off_time:
        self.hands_off = True
        self.hands_off_start = current_time
        self.hands_off_duration = random.uniform(3.0, 8.0)
      elif self.hands_off and (current_time - self.hands_off_start) > self.hands_off_duration:
        self.hands_off = False
        self.next_hands_off_time = self.elapsed + random.uniform(60.0, 300.0)

  def get_driver_torque(self) -> float:
    return self.driver_torque

  def is_steering_pressed(self) -> bool:
    """abs(driver_torque) > STEER_THRESHOLD means steeringPressed in Toyota."""
    return abs(self.driver_torque) > STEER_THRESHOLD

  def is_door_open(self) -> bool:
    return self.door_open

  def is_seatbelt_latched(self) -> bool:
    return self.seatbelt_latched

  def is_parking_brake(self) -> bool:
    return self.parking_brake

  def is_brake_hold_active(self) -> bool:
    return self.brake_hold_active

  def is_vsc_disabled(self) -> bool:
    return self.vsc_disabled


class SimulatedVehicle:
  """Models vehicle dynamics that naturally produce real-car conditions.

  - Startup: canValid=False, vehicleSensorsInvalid, accFaulted transition
  - CAN bus glitch: occasional frame loss, counter mismatch
  - ACC fault: after CAN glitch recovery
  - Speed profile with realistic behavior
  """

  def __init__(self):
    self.faults_enabled = not env_bool("FAKE_FAULT_DISABLE", False)
    self.elapsed = 0.0

    # CAN validity: startup takes time for parser to sync
    self.can_valid = False
    self.can_valid_after_frames = random.randint(5, 15)  # frames until valid

    # CAN bus glitch simulation
    self.can_glitch_active = False
    self.can_glitch_end_time = 0.0
    self.next_can_glitch_time = random.uniform(20.0, 60.0)
    self.can_glitch_count = 0

    # CAN bus-off (very rare, causes canTimeout)
    self.can_bus_off = False
    self.can_bus_off_end_time = 0.0
    self.next_bus_off_time = random.uniform(300.0, 600.0)

    # ACC fault
    self.acc_faulted = False
    self.acc_fault_end_time = 0.0

    # TEMP_ACC_FAULTED (non-critical, common during startup/transition)
    self.temp_acc_faulted = True  # True during startup
    self.temp_acc_fault_end_time = random.uniform(3.0, 8.0)

    # LOW_SPEED_LOCKOUT (PCM_CRUISE_2): 2 = lockout → accFaulted
    # Real cars set this when stopping below ~25mph with cruise active
    self.low_speed_lockout = 0  # 0=normal, 1=transition, 2=locked out
    self.next_lockout_time = random.uniform(20.0, 60.0)
    self.lockout_end_time = 0.0

    # BSM (blind spot monitoring)
    self.left_blindspot = False
    self.right_blindspot = False
    self.next_bsm_change_time = random.uniform(5.0, 15.0)

    # vehicleSensorsInvalid — lasts until EPS calibrates
    self.sensors_invalid = True  # True during startup until STEER_ANGLE_INITIALIZING clears
    self.sensors_valid_after = random.uniform(1.5, 3.0)

    # AEB/FCW (very rare)
    self.stock_aeb = False
    self.stock_fcw = False
    self.aeb_end_time = 0.0
    self.next_aeb_time = random.uniform(120.0, 300.0)

    # Frame counter for CAN validity
    self.frame_count = 0

  def update(self, dt: float, current_time: float, speed_kph: float):
    self.elapsed += dt
    self.frame_count += 1

    # === CAN validity ===
    # CAN parser needs to see all expected messages with valid counters
    # During startup, this takes several frames
    if not self.can_valid:
      if self.frame_count >= self.can_valid_after_frames and not self.can_glitch_active:
        self.can_valid = True

    # === CAN bus glitch ===
    # Real cars occasionally have CAN frame loss (EMI, connector issue, etc.)
    # This causes canValid=False temporarily
    if self.faults_enabled and not self.can_glitch_active:
      if self.elapsed > self.next_can_glitch_time:
        self.can_glitch_active = True
        self.can_glitch_count += 1
        glitch_duration = random.uniform(0.05, 0.15)  # 50-150ms glitch
        self.can_glitch_end_time = current_time + glitch_duration
        # CAN glitch causes canValid to go False (parser sees counter gap)
        self.can_valid = False
        # After glitch, trigger ACC fault (common in real cars)
        if random.random() < 0.4:  # 40% chance of ACC fault after glitch
          self.acc_faulted = True
          self.acc_fault_end_time = current_time + random.uniform(0.5, 2.0)

    if self.can_glitch_active and current_time > self.can_glitch_end_time:
      self.can_glitch_active = False
      self.can_valid_after_frames = self.frame_count + random.randint(2, 5)
      self.next_can_glitch_time = self.elapsed + random.uniform(20.0, 90.0)

    # === CAN bus-off (very rare) ===
    # When CAN error count exceeds threshold, bus goes off
    if self.faults_enabled and not self.can_bus_off:
      if self.elapsed > self.next_bus_off_time:
        self.can_bus_off = True
        self.can_bus_off_end_time = current_time + random.uniform(0.1, 0.3)  # 100-300ms
        self.next_bus_off_time = self.elapsed + random.uniform(300.0, 900.0)

    if self.can_bus_off and current_time > self.can_bus_off_end_time:
      self.can_bus_off = False

    # === ACC fault recovery ===
    if self.acc_faulted and current_time > self.acc_fault_end_time:
      self.acc_faulted = False

    # === TEMP_ACC_FAULTED ===
    if self.temp_acc_faulted and current_time > self.temp_acc_fault_end_time:
      self.temp_acc_faulted = False
    # Occasionally re-trigger during CAN glitch
    if self.can_glitch_active and not self.temp_acc_faulted:
      self.temp_acc_faulted = True
      self.temp_acc_fault_end_time = current_time + random.uniform(0.5, 1.5)

    # === LOW_SPEED_LOCKOUT ===
    # Real Toyota: when car decelerates below ~25mph with ACC active,
    # PCM sets LOW_SPEED_LOCKOUT=2, which openpilot treats as accFaulted
    if self.faults_enabled and self.low_speed_lockout == 0:
      if self.elapsed > self.next_lockout_time and speed_kph < 30.0 and speed_kph > 5.0:
        self.low_speed_lockout = 2  # locked out
        self.lockout_end_time = current_time + random.uniform(3.0, 10.0)
    if self.low_speed_lockout == 2 and current_time > self.lockout_end_time:
      self.low_speed_lockout = 0
      self.next_lockout_time = self.elapsed + random.uniform(30.0, 120.0)

    # === BSM (blind spot monitoring) ===
    if self.elapsed > self.next_bsm_change_time:
      self.left_blindspot = random.random() < 0.2
      self.right_blindspot = random.random() < 0.2
      self.next_bsm_change_time = self.elapsed + random.uniform(3.0, 15.0)

    # === vehicleSensorsInvalid ===
    if self.sensors_invalid and self.elapsed > self.sensors_valid_after:
      self.sensors_invalid = False
    # Re-trigger during CAN glitch (sensor data unreliable)
    if self.can_glitch_active and not self.sensors_invalid:
      self.sensors_invalid = True
    if not self.can_glitch_active and self.sensors_invalid and self.elapsed > self.sensors_valid_after:
      self.sensors_invalid = False

    # === Stock AEB/FCW ===
    if self.faults_enabled and not self.stock_aeb:
      if self.elapsed > self.next_aeb_time and speed_kph > 20.0:
        self.stock_aeb = True
        self.aeb_end_time = current_time + random.uniform(0.3, 1.0)
        self.stock_fcw = random.random() < 0.5  # 50% chance of FCW with AEB
        self.next_aeb_time = self.elapsed + random.uniform(120.0, 600.0)

    if self.stock_aeb and current_time > self.aeb_end_time:
      self.stock_aeb = False
      self.stock_fcw = False

  def is_can_valid(self) -> bool:
    return self.can_valid

  def is_can_timeout(self) -> bool:
    return self.can_bus_off

  def is_can_glitch(self) -> bool:
    return self.can_glitch_active

  def is_acc_faulted(self) -> bool:
    return self.acc_faulted

  def is_temp_acc_faulted(self) -> bool:
    return self.temp_acc_faulted

  def is_sensors_invalid(self) -> bool:
    return self.sensors_invalid

  def is_stock_aeb(self) -> bool:
    return self.stock_aeb

  def is_stock_fcw(self) -> bool:
    return self.stock_fcw

  def get_low_speed_lockout(self) -> int:
    return self.low_speed_lockout

  def is_left_blindspot(self) -> bool:
    return self.left_blindspot

  def is_right_blindspot(self) -> bool:
    return self.right_blindspot


class SimulatedEPS:
  """Physics-based EPS model that produces realistic LKA_STATE.

  The EPS in a real Toyota has internal checks:
  1. Rate limit: torque command changes faster than ~40 units/step → LKA_STATE=9
  2. Error limit: |torque_cmd - eps_motor_torque| > STEER_ERROR_MAX (350) → LKA_STATE=9
  3. Timeout: no STEERING_LKA for >50ms → LKA_STATE=9
  4. Driver override: strong driver torque while LKA active → LKA_STATE=9

  Permanent faults:
  5. LKA_STATE=3: After prolonged temp fault (>2s dropout → 3)
  6. LKA_STATE=17: Prolonged high driver torque while LKA active
  """

  def __init__(self):
    self.faults_enabled = not env_bool("FAKE_FAULT_DISABLE", False)

    # EPS motor torque state (first-order lag model)
    self.eps_torque = 0.0
    self.eps_torque_target = 0.0
    self.torque_time_constant = EPS_TORQUE_LAG

    # LKA command tracking
    self.last_lka_torque_cmd = 0
    self.last_lka_time = 0.0
    self.lka_request = False
    self.lka_active = False

    # LKA_STATE: what the EPS reports back
    self.lka_state = LKA_STATE_STANDBY
    self.fault_recovery_time = 0.0

    # Temp fault duration tracking (for perm fault transition)
    self.temp_fault_start_time = 0.0
    self.in_temp_fault = False

    # Permanent fault from driver torque
    self.driver_torque_perm_fault_time = 0.0
    self.high_driver_torque_duration = 0.0

    # CAN message timing (for dropout detection)
    self.last_steer_sensor_time = 0.0
    self.steer_sensor_dropout = False

  def update(self, dt: float, current_time: float, driver_torque: float = 0.0):
    """Update EPS state. Called at CAN rate (~50Hz)."""
    if not self.faults_enabled:
      self.steer_sensor_dropout = False
      self.lka_state = LKA_STATE_ACTIVE if self.lka_active else LKA_STATE_STANDBY
      return

    # === EPS motor torque: first-order lag tracking ===
    if self.lka_active and self.lka_request:
      self.eps_torque_target = self.last_lka_torque_cmd
    else:
      self.eps_torque_target = 0.0

    alpha = 1.0 - math.exp(-dt / self.torque_time_constant)
    self.eps_torque += (self.eps_torque_target - self.eps_torque) * alpha
    self.eps_torque += random.gauss(0, 2.0)
    self.eps_torque = max(-STEER_MAX, min(STEER_MAX, self.eps_torque))

    # === LKA_STATE determination ===
    if not self.lka_active:
      # Not active → standby
      self.lka_state = LKA_STATE_STANDBY
      self.fault_recovery_time = 0.0
      self.in_temp_fault = False
      self.high_driver_torque_duration = 0.0
    else:
      # Check for fault conditions (same checks a real EPS does)
      fault_detected = False

      # Check 1: Timeout — no STEERING_LKA for too long
      lka_age = current_time - self.last_lka_time
      if lka_age > 0.06:  # 60ms timeout
        fault_detected = True

      # Check 2: Error limit — EPS can't track the command
      torque_delta = abs(self.last_lka_torque_cmd - self.eps_torque)
      if torque_delta > STEER_ERROR_MAX:
        fault_detected = True

      # Check 3: Absolute torque limit exceeded
      if abs(self.last_lka_torque_cmd) > STEER_MAX:
        fault_detected = True

      # Check 4: High driver torque while LKA active
      # If driver applies >300 torque for >1.5s continuously, EPS faults
      if abs(driver_torque) > 300:
        self.high_driver_torque_duration += dt
        if self.high_driver_torque_duration > 1.5:
          # LKA_STATE=17: prolonged high driver torque (permanent fault)
          self.lka_state = LKA_STATE_PERM_FAULT_2
          self.fault_recovery_time = random.uniform(3.0, 8.0)
          self.high_driver_torque_duration = 0.0
          self.in_temp_fault = False
          return
      else:
        self.high_driver_torque_duration = max(0, self.high_driver_torque_duration - dt * 2)

      # State machine for temp → perm fault transition
      if fault_detected:
        if not self.in_temp_fault:
          self.in_temp_fault = True
          self.temp_fault_start_time = current_time
          self.lka_state = LKA_STATE_TEMP_FAULT_1  # message dropout fault
          self.fault_recovery_time = random.uniform(0.5, 2.0)
        else:
          # Already in temp fault — check if it's been too long
          temp_fault_duration = current_time - self.temp_fault_start_time
          if temp_fault_duration > 2.0 and self.lka_state == LKA_STATE_TEMP_FAULT_1:
            # After 2s of temp fault, escalate to temp_fault_2 (prolonged dropout)
            self.lka_state = LKA_STATE_TEMP_FAULT_2
          if temp_fault_duration > 3.5:
            # After 3.5s total, EPS enters permanent fault (LKA_STATE=3)
            # This is what the comment in carstate.py says:
            # "lka/lta msg drop out: goes to 9 then 11 for a combined total of
            #  2 seconds, then 3"
            self.lka_state = LKA_STATE_PERM_FAULT_1
            self.fault_recovery_time = random.uniform(2.0, 5.0)
            self.in_temp_fault = False
            return
      else:
        # No fault detected — recover if we were in fault
        if self.in_temp_fault:
          self.fault_recovery_time -= dt
          if self.fault_recovery_time <= 0:
            self.lka_state = LKA_STATE_ACTIVE
            self.in_temp_fault = False
        elif self.lka_state in (LKA_STATE_PERM_FAULT_1, LKA_STATE_PERM_FAULT_2):
          # Permanent fault recovery
          self.fault_recovery_time -= dt
          if self.fault_recovery_time <= 0:
            self.lka_state = LKA_STATE_STANDBY
        elif self.lka_state not in (LKA_STATE_TEMP_FAULT_1, LKA_STATE_TEMP_FAULT_2,
                                    LKA_STATE_TEMP_FAULT_3, LKA_STATE_TEMP_FAULT_4,
                                    LKA_STATE_PERM_FAULT_1, LKA_STATE_PERM_FAULT_2):
          self.lka_state = LKA_STATE_ACTIVE

    # === CAN message dropout ===
    sensor_age = current_time - self.last_steer_sensor_time
    self.steer_sensor_dropout = sensor_age > 0.04  # >40ms gap

  def process_lka_command(self, torque_cmd: float, steer_req: bool, current_time: float):
    """Called when STEERING_LKA message is received from openpilot."""
    self.last_lka_torque_cmd = torque_cmd
    self.lka_request = steer_req
    self.lka_active = steer_req
    self.last_lka_time = current_time

  def get_lka_state(self):
    return self.lka_state

  def get_eps_torque(self):
    return self.eps_torque

  def get_steer_sensor_dropout(self):
    return self.steer_sensor_dropout

  def mark_steer_sensor_sent(self, current_time: float):
    self.last_steer_sensor_time = current_time


class SimulatedPanda:
  """Models panda hardware behavior that produces real-car fault conditions.

  - relayMalfunction: During startup, relay may not engage properly
  - interruptRateCan*: CAN interrupt rate issues (occasional)
  - heartbeatLost: Very rare
  - spiErrorCount: Occasional SPI glitches
  - faultStatus: Transitions through none→faultTemp→none
  - safetyRxChecksInvalid: From EPS sensor dropout
  """

  def __init__(self):
    self.faults_enabled = not env_bool("FAKE_FAULT_DISABLE", False)
    self.elapsed = 0.0

    # Panda fault status
    self.fault_status = "none"  # none, faultTemp, faultPerm
    self.faults = []  # list of active FaultType strings
    self.fault_end_time = 0.0

    # SPI errors
    self.spi_error_count = 0
    self.next_spi_error_time = random.uniform(60.0, 300.0)

    # Heartbeat lost (very rare)
    self.heartbeat_lost = False
    self.heartbeat_lost_end_time = 0.0
    self.next_heartbeat_lost_time = random.uniform(300.0, 900.0)

    # Relay malfunction: occurs briefly during startup
    self.relay_malfunction = True  # True during startup
    self.relay_ok_after = random.uniform(0.5, 1.5)

    # Interrupt rate issues (occasional)
    self.interrupt_rate_fault = None
    self.interrupt_rate_fault_end_time = 0.0
    self.next_interrupt_rate_time = random.uniform(30.0, 120.0)

  def update(self, dt: float, current_time: float, can_glitch: bool = False):
    self.elapsed += dt

    # === Relay malfunction ===
    if self.relay_malfunction and self.elapsed > self.relay_ok_after:
      self.relay_malfunction = False

    # === SPI errors ===
    if self.faults_enabled and self.elapsed > self.next_spi_error_time:
      self.spi_error_count += random.randint(1, 3)
      self.next_spi_error_time = self.elapsed + random.uniform(60.0, 300.0)

    # === Heartbeat lost ===
    if self.faults_enabled and not self.heartbeat_lost:
      if self.elapsed > self.next_heartbeat_lost_time:
        self.heartbeat_lost = True
        self.heartbeat_lost_end_time = current_time + random.uniform(0.1, 0.5)
        self.next_heartbeat_lost_time = self.elapsed + random.uniform(300.0, 900.0)

    if self.heartbeat_lost and current_time > self.heartbeat_lost_end_time:
      self.heartbeat_lost = False

    # === Interrupt rate fault ===
    if self.faults_enabled and self.interrupt_rate_fault is None:
      if self.elapsed > self.next_interrupt_rate_time:
        # Pick a random CAN bus interrupt rate fault
        bus = random.choice([1, 2, 3])
        self.interrupt_rate_fault = f"interruptRateCan{bus}"
        self.interrupt_rate_fault_end_time = current_time + random.uniform(0.5, 2.0)
        self.next_interrupt_rate_time = self.elapsed + random.uniform(60.0, 300.0)

    if self.interrupt_rate_fault and current_time > self.interrupt_rate_fault_end_time:
      self.interrupt_rate_fault = None

    # === Fault status and faults list ===
    self.faults = []
    if self.relay_malfunction:
      self.faults.append("relayMalfunction")
      self.fault_status = "faultTemp"
    elif self.interrupt_rate_fault:
      self.faults.append(self.interrupt_rate_fault)
      self.fault_status = "faultTemp"
    elif can_glitch:
      # CAN glitch can cause temporary panda fault
      self.fault_status = "faultTemp"
    else:
      self.fault_status = "none"

    # If we had a fault and it cleared, ensure we don't stay in faultTemp
    if self.fault_status == "faultTemp" and not self.faults and not can_glitch:
      # Brief delay before clearing
      if not hasattr(self, '_fault_clear_delay'):
        self._fault_clear_delay = current_time + 0.5
      if current_time > self._fault_clear_delay:
        self.fault_status = "none"
        del self._fault_clear_delay

  def get_fault_status(self) -> str:
    return self.fault_status

  def get_faults(self) -> list:
    return self.faults

  def is_heartbeat_lost(self) -> bool:
    return self.heartbeat_lost

  def get_spi_error_count(self) -> int:
    return self.spi_error_count


def build_honda_can_frames(packer: CANPacker, speed_kph: float, left_blinker: bool, right_blinker: bool):
  speed = max(0.0, speed_kph)
  is_moving = 1 if speed >= 1.0 else 0

  frames = []
  frames.append(packer.make_can_msg("ENGINE_DATA", 0, {"XMISSION_SPEED": speed}))
  frames.append(packer.make_can_msg("WHEEL_SPEEDS", 0, {
    "WHEEL_SPEED_FL": speed,
    "WHEEL_SPEED_FR": speed,
    "WHEEL_SPEED_RL": speed,
    "WHEEL_SPEED_RR": speed,
  }))
  frames.append(packer.make_can_msg("SCM_BUTTONS", 0, {"CRUISE_BUTTONS": 0}))
  frames.append(packer.make_can_msg("GEARBOX_CVT", 0, {"SELECTED_D": 1, "GEAR_SHIFTER": 8}))
  frames.append(packer.make_can_msg("GAS_PEDAL_2", 0, {}))
  frames.append(packer.make_can_msg("SEATBELT_STATUS", 0, {"SEATBELT_DRIVER_LATCHED": 1}))
  frames.append(packer.make_can_msg("STEER_STATUS", 0, {"STEER_TORQUE_SENSOR": 0}))
  frames.append(packer.make_can_msg("STEERING_SENSORS", 0, {"STEER_ANGLE": 0}))
  frames.append(packer.make_can_msg("VSA_STATUS", 0, {}))
  frames.append(packer.make_can_msg("STANDSTILL", 0, {"WHEELS_MOVING": is_moving}))
  frames.append(packer.make_can_msg("STEER_MOTOR_TORQUE", 0, {}))
  frames.append(packer.make_can_msg("EPB_STATUS", 0, {}))
  frames.append(packer.make_can_msg("DOORS_STATUS", 0, {}))
  frames.append(packer.make_can_msg("CRUISE", 0, {}))
  frames.append(packer.make_can_msg("CRUISE_FAULT_STATUS", 0, {}))
  frames.append(packer.make_can_msg("SCM_FEEDBACK", 0, {
    "MAIN_ON": 1,
    "LEFT_BLINKER": left_blinker,
    "RIGHT_BLINKER": right_blinker,
  }))
  frames.append(packer.make_can_msg("POWERTRAIN_DATA", 0, {
    "ACC_STATUS": 0,
    "PEDAL_GAS": 0,
    "ENGINE_RPM": speed * 30.0,
    "GAS_PRESSED": 1 if speed > 1.0 else 0,
  }))
  frames.append(packer.make_can_msg("CAR_SPEED", 0, {
    "CAR_SPEED": speed,
    "ROUGH_CAR_SPEED": round(speed),
  }))
  frames.append(packer.make_can_msg("STEERING_CONTROL", 2, {}))
  frames.append(packer.make_can_msg("ACC_HUD", 2, {}))
  frames.append(packer.make_can_msg("LKAS_HUD", 2, {}))
  return frames


def build_toyota_can_frames(packer: CANPacker, speed_kph: float = 0.0, left_blinker: bool = False,
                            right_blinker: bool = False, frame_idx: int = 0,
                            sim_steer_angle: float | None = None, lka_active: bool = False,
                            lka_state: int = 5, lta_state: int = 1,
                            eps_torque: float = 0.0,
                            driver: SimulatedDriver | None = None,
                            vehicle: SimulatedVehicle | None = None):
  """Build realistic Toyota Corolla TSS2 CAN frames with all real-car error states."""
  speed_kph = max(0.0, speed_kph)
  is_moving = speed_kph >= 1.0

  # Steering angle and torque
  if lka_active and sim_steer_angle is not None:
    steer_angle = sim_steer_angle
    steer_rate = 0.0
  else:
    steer_angle = 20.0 * math.sin(2.0 * math.pi * frame_idx / (50.0 * 30.0))
    steer_rate = 20.0 * 2.0 * math.pi / (50.0 * 30.0) * math.cos(2.0 * math.pi * frame_idx / (50.0 * 30.0))

  # Driver torque from simulated driver
  driver_torque = 0.0
  if driver is not None:
    driver_torque = driver.get_driver_torque()

  # STEER_ANGLE_INITIALIZING: True during startup (first ~20 frames)
  # Real EPS needs time to calibrate the steering angle sensor
  steer_angle_initializing = 1 if (vehicle is not None and vehicle.is_sensors_invalid()) else 0

  turn_signal = 0
  if left_blinker:
    turn_signal = 1
  elif right_blinker:
    turn_signal = 2

  # Skip STEER_TORQUE_SENSOR during CAN glitch (causes canValid=False + safetyRxChecksInvalid)
  skip_steer_sensor = vehicle is not None and vehicle.is_can_glitch()

  frames = []

  # STEER_TORQUE_SENSOR — skipped during CAN glitch
  if not skip_steer_sensor:
    frames.append(packer.make_can_msg("STEER_TORQUE_SENSOR", 0, {
      "STEER_TORQUE_DRIVER": driver_torque,
      "STEER_TORQUE_EPS": int(eps_torque),
      "STEER_ANGLE": steer_angle,
      "STEER_ANGLE_INITIALIZING": steer_angle_initializing,
      "STEER_OVERRIDE": 1 if abs(driver_torque) > STEER_THRESHOLD else 0,
    }))

  # EPS_STATUS — LKA_STATE determines steerFaultTemporary/Permanent
  frames.append(packer.make_can_msg("EPS_STATUS", 0, {
    "LKA_STATE": lka_state,
    "LTA_STATE": lta_state,
    "IPAS_STATE": 0,
  }))

  # ACC_FAULTED from vehicle simulation
  acc_faulted = 1 if (vehicle is not None and vehicle.is_acc_faulted()) else 0
  temp_acc_faulted = 1 if (vehicle is not None and vehicle.is_temp_acc_faulted()) else 0
  low_speed_lockout = vehicle.get_low_speed_lockout() if vehicle is not None else 0

  # Door/seatbelt/parking from driver simulation
  door_fl = 1 if (driver is not None and driver.is_door_open()) else 0
  seatbelt_unlatched = 0 if (driver is not None and driver.is_seatbelt_latched()) else 1
  parking_brake = 1 if (driver is not None and driver.is_parking_brake()) else 0

  # VSC/ESP from driver simulation
  vsc_disabled = 1 if (driver is not None and driver.is_vsc_disabled()) else 0
  tc_disabled = vsc_disabled
  brake_hold = 1 if (driver is not None and driver.is_brake_hold_active()) else 0

  frames.extend([
    packer.make_can_msg("WHEEL_SPEEDS", 0, {
      "WHEEL_SPEED_FL": speed_kph,
      "WHEEL_SPEED_FR": speed_kph,
      "WHEEL_SPEED_RL": speed_kph,
      "WHEEL_SPEED_RR": speed_kph,
    }),
    packer.make_can_msg("PCM_CRUISE", 0, {
      "CRUISE_ACTIVE": 0,
      "CRUISE_STATE": 0,
      "GAS_RELEASED": 1 if not is_moving else 0,
      "CANCEL_REQ": 0,
      "ACC_BRAKING": 0,
      "NEUTRAL_FORCE": -58,
    }),
    packer.make_can_msg("PCM_CRUISE_2", 0, {
      "MAIN_ON": 1,
      "SET_SPEED": 35,
      "LOW_SPEED_LOCKOUT": low_speed_lockout,
      "BRAKE_PRESSED": 0,
      "ACC_FAULTED": acc_faulted,
      "PCM_FOLLOW_DISTANCE": 2,
    }),
    packer.make_can_msg("GEAR_PACKET", 0, {
      "GEAR": 4,
      "DRIVE_ENGAGED": 1,
      "SPORT_ON": 0,
      "ECON_ON": 0,
    }),
    packer.make_can_msg("BRAKE_MODULE", 0, {
      "BRAKE_PRESSED": 0,
      "BRAKE_PRESSURE": 0.0,
      "BRAKE_POSITION": 0.0,
    }),
    packer.make_can_msg("STEER_ANGLE_SENSOR", 0, {
      "STEER_ANGLE": steer_angle,
      "STEER_FRACTION": steer_angle - math.floor(steer_angle),
      "STEER_RATE": steer_rate,
    }),
    packer.make_can_msg("ENGINE_RPM", 0, {
      "RPM": speed_kph * 30.0 if is_moving else 800.0,
      "ENGINE_RUNNING": 1,
    }),
    packer.make_can_msg("BODY_CONTROL_STATE", 0, {
      "SEATBELT_DRIVER_UNLATCHED": seatbelt_unlatched,
      "PARKING_BRAKE": parking_brake,
      "DOOR_OPEN_FL": door_fl,
      "DOOR_OPEN_FR": 0,
      "DOOR_OPEN_RL": 0,
      "DOOR_OPEN_RR": 0,
    }),
    packer.make_can_msg("VSC1S07", 0, {
      "GVC": 0.36,
      "BRKON": 0,
      "FABS": 0,
    }),
    packer.make_can_msg("ESP_CONTROL", 0, {
      "TC_DISABLED": tc_disabled,
      "VSC_DISABLED": vsc_disabled,
      "BRAKE_HOLD_ENABLED": 1,
      "BRAKE_HOLD_ACTIVE": brake_hold,
      "BRAKE_LIGHTS_ACC": 0,
    }),
    packer.make_can_msg("PCM_CRUISE_SM", 0, {
      "MAIN_ON": 0,
      "CRUISE_CONTROL_STATE": 2,
      "UI_SET_SPEED": 39,
      "TEMP_ACC_FAULTED": temp_acc_faulted,
    }),
    packer.make_can_msg("BLINKERS_STATE", 0, {
      "TURN_SIGNALS": turn_signal,
    }),
    packer.make_can_msg("LIGHT_STALK", 0, {
      "LOW_BEAM": 1,
      "HIGH_BEAM": 0,
      "TAIL_LIGHT": 1,
      "AUTO_HIGH_BEAM": 0,
    }),
    packer.make_can_msg("BODY_CONTROL_STATE_2", 0, {
      "UNITS": 1,
    }),
  ])

  # BSM (Blind Spot Monitoring) — only if enableBsm
  if vehicle is not None:
    l_adj = 1 if vehicle.is_left_blindspot() else 0
    l_app = 1 if (vehicle.is_left_blindspot() and random.random() < 0.3) else 0
    r_adj = 1 if vehicle.is_right_blindspot() else 0
    r_app = 1 if (vehicle.is_right_blindspot() and random.random() < 0.3) else 0
    frames.append(packer.make_can_msg("BSM", 0, {
      "L_ADJACENT": l_adj,
      "L_APPROACHING": l_app,
      "R_ADJACENT": r_adj,
      "R_APPROACHING": r_app,
    }))

  # PRE_COLLISION_2 on bus 0 (needed for brake hold feature + stock AEB)
  aeb_active = vehicle is not None and vehicle.is_stock_aeb()
  frames.append(packer.make_can_msg("PRE_COLLISION_2", 0, {
    "DSS1GDRV": -2.0 if aeb_active else 0.0,
    "PCSALM": 1 if aeb_active else 0,
    "IBTRGR": 1 if aeb_active else 0,
    "PBATRGR": 1 if aeb_active else 0,
    "PREFILL": 1 if aeb_active else 0,
    "AVSTRGR": 1 if aeb_active else 0,
  }))

  # Bus 2: Camera
  # AEB/FCW from vehicle simulation
  fcw = 1 if (vehicle is not None and vehicle.is_stock_fcw()) else 0

  frames.extend([
    packer.make_can_msg("ACC_CONTROL", 2, {
      "ACCEL_CMD": 0,
      "ALLOW_LONG_PRESS": 1,
      "ACC_MALFUNCTION": 0,
      "RADAR_DIRTY": 0,
      "DISTANCE": 0,
      "MINI_CAR": 0,
      "ACC_TYPE": 1,
      "CANCEL_REQ": 0,
      "PERMIT_BRAKING": 0,
      "RELEASE_STANDSTILL": 0,
    }),
    packer.make_can_msg("PCS_HUD", 2, {
      "PCS_OFF": 0,
      "PCS_INDICATOR": 0,
      "FCW": fcw,
      "SET_ME_X20": 32,
    }),
    packer.make_can_msg("LKAS_HUD", 2, {
      "LDA_ALERT": 0,
      "LKAS_STATUS": 0,
      "LDA_UNAVAILABLE": 0,
      "LDA_MALFUNCTION": 0,
      "LDA_UNAVAILABLE_QUIET": 0,
      "ADJUSTING_CAMERA": 0,
      "LDA_SENSITIVITY": 1,
      "LDA_SA_TOGGLE": 1,
      "LANE_SWAY_TOGGLE": 1,
      "LANE_SWAY_SENSITIVITY": 2,
      "LDW_EXIST": 1,
      "SET_ME_X01": 1,
      "SET_ME_X02": 18,
    }),
    packer.make_can_msg("RSA1", 2, {}),
    packer.make_can_msg("RSA2", 2, {}),
    # PRE_COLLISION on bus 2 — stockAeb needs PRECOLLISION_ACTIVE + FORCE < -1e-5
    packer.make_can_msg("PRE_COLLISION", 2, {
      "STATE": 3 if aeb_active else 0,
      "BRAKE_STATUS": 0,
      "PRECOLLISION_ACTIVE": 1 if aeb_active else 0,
      "FORCE": -0.5 if aeb_active else 0.0,
    }),
    # PRE_COLLISION_2 on bus 2 (for brake hold + stock AEB camera bus)
    packer.make_can_msg("PRE_COLLISION_2", 2, {
      "DSS1GDRV": -2.0 if aeb_active else 0.0,
      "PCSALM": 1 if aeb_active else 0,
      "IBTRGR": 1 if aeb_active else 0,
      "PBATRGR": 1 if aeb_active else 0,
      "PREFILL": 1 if aeb_active else 0,
      "AVSTRGR": 1 if aeb_active else 0,
    }),
  ])

  return frames


class FakePandaState:
  """Maintains realistic, evolving panda state across frames."""

  def __init__(self):
    self.panda_type = os.getenv("FAKE_PANDA_TYPE", "blackPanda")
    self.safety_model = None
    self.safety_param = 0
    self.alternative_experience = 0
    self.ignition = True

    self.voltage_mv = 12800
    self.current_ma = 350
    self.uptime = 0
    self.interrupt_load = 0.08

    self.harness_status = "flipped"
    self.sbu1_voltage = 0.048
    self.sbu2_voltage = 0.541

    self.can_speed = 500
    self.can_total_rx = [0, 0, 0]
    self.can_total_tx = [0, 0, 0]
    self.can_total_fwd = [0, 0, 0]
    self.can_total_err = [0, 0, 0]
    self.can_core_reset_cnt = [0, 17, 0]
    self.can_irq_rate = [0, 0, 0]

    # Startup phase
    self.startup_phase = True
    self.startup_elapsed = 0.0
    self.startup_duration = 1.5

    # Simulated subsystems (produce ALL real-car error states)
    self.eps = SimulatedEPS()
    self.driver = SimulatedDriver()
    self.vehicle = SimulatedVehicle()
    self.panda = SimulatedPanda()

    self.power_save_enabled = False

  def update(self, dt: float, controls_allowed: bool, current_time: float, speed_kph: float = 0.0):
    self.uptime += int(dt)
    self.startup_elapsed += dt

    # Voltage: ~13.6V engine running
    base_voltage = 12800 + 800 * (1 if self.ignition else 0)
    self.voltage_mv = int(base_voltage + random.gauss(0, 30))
    self.voltage_mv = max(11000, min(15000, self.voltage_mv))

    # Current
    base_current = 350 if controls_allowed else 200
    self.current_ma = int(base_current + random.gauss(0, 20))
    self.current_ma = max(0, min(1000, self.current_ma))

    # Interrupt load
    self.interrupt_load = 0.08 + 0.02 * math.sin(current_time * 0.1) + random.gauss(0, 0.005)
    self.interrupt_load = max(0.0, min(1.0, self.interrupt_load))

    # SBU voltages
    self.sbu1_voltage = 0.048 + random.gauss(0, 0.002)
    self.sbu2_voltage = 0.541 + random.gauss(0, 0.003)

    # CAN counters
    msgs_per_update = int(50 * dt)
    self.can_total_rx[0] += int(msgs_per_update * 10 * (1 + random.gauss(0, 0.05)))
    self.can_total_rx[1] += int(msgs_per_update * 6 * (1 + random.gauss(0, 0.05)))
    self.can_total_rx[2] += int(msgs_per_update * 10 * (1 + random.gauss(0, 0.05)))

    if controls_allowed:
      self.can_total_tx[0] += int(msgs_per_update * 1.5)
      self.can_total_tx[2] += int(msgs_per_update * 1.0)
      self.can_total_fwd[0] += int(msgs_per_update * 0.5)
      self.can_total_fwd[2] += int(msgs_per_update * 0.5)

    # CAN errors: natural accumulation + spike during bus glitch
    if self.vehicle.is_can_glitch() or self.vehicle.is_can_timeout():
      self.can_total_err[0] += random.randint(5, 20)
      self.can_total_err[1] += random.randint(2, 10)
    elif random.random() < 0.001:
      self.can_total_err[0] += random.randint(1, 2)

    # IRQ rates
    self.can_irq_rate[0] = int(3000 + random.gauss(0, 100))
    self.can_irq_rate[1] = int(2000 + random.gauss(0, 80))
    self.can_irq_rate[2] = int(3000 + random.gauss(0, 100))

    # Startup phase
    self.startup_phase = self.startup_elapsed < self.startup_duration

    # Update all subsystems
    lka_active = self.eps.lka_active
    self.driver.update(dt, current_time, lka_active, speed_kph)
    self.vehicle.update(dt, current_time, speed_kph)
    self.eps.update(dt, current_time, self.driver.get_driver_torque())
    self.panda.update(dt, current_time, self.vehicle.is_can_glitch())

  def get_current_safety_model(self):
    if self.startup_phase:
      return "noOutput"
    return self.safety_model

  def get_current_safety_param(self):
    if self.startup_phase:
      return 0
    return self.safety_param

  def get_current_controls_allowed(self):
    if self.startup_phase:
      return False
    return True

  def fill_can_state(self, cs, bus_idx: int):
    cs.busOff = self.vehicle.is_can_timeout() and bus_idx == 0
    cs.busOffCnt = 1 if self.vehicle.is_can_timeout() else 0
    cs.errorWarning = self.vehicle.is_can_glitch()
    cs.errorPassive = self.vehicle.is_can_glitch()
    cs.lastError = "bit1Error" if self.vehicle.is_can_glitch() else "noError"
    cs.lastStoredError = "noError"
    cs.lastDataError = "bit1Error" if self.vehicle.is_can_glitch() else "noError"
    cs.lastDataStoredError = "noError"
    cs.receiveErrorCnt = random.randint(0, 5) if self.vehicle.is_can_glitch() else 0
    cs.transmitErrorCnt = random.randint(0, 5) if self.vehicle.is_can_glitch() else 0
    cs.totalErrorCnt = self.can_total_err[bus_idx]
    cs.totalTxLostCnt = 0
    cs.totalRxLostCnt = 0
    cs.totalTxCnt = self.can_total_tx[bus_idx]
    cs.totalRxCnt = self.can_total_rx[bus_idx]
    cs.totalFwdCnt = self.can_total_fwd[bus_idx]
    cs.canSpeed = self.can_speed
    cs.canDataSpeed = 0
    cs.canfdEnabled = False
    cs.brsEnabled = False
    cs.canfdNonIso = False
    cs.irq0CallRate = self.can_irq_rate[0] if bus_idx == 0 else 0
    cs.irq1CallRate = self.can_irq_rate[1] if bus_idx == 1 else 0
    cs.irq2CallRate = self.can_irq_rate[2] if bus_idx == 2 else 0
    cs.canCoreResetCnt = self.can_core_reset_cnt[bus_idx]


def main() -> None:
  signal.signal(signal.SIGINT, handle_signal)
  signal.signal(signal.SIGTERM, handle_signal)

  fps = FakePandaState()

  can_enabled = env_bool("FAKE_CAN_ENABLED", True)
  can_profile = os.getenv("FAKE_CAN_PROFILE", "toyota").strip().lower()

  safety_model_env = os.getenv("FAKE_PANDA_SAFETY_MODEL")
  if safety_model_env is None and can_enabled and can_profile == "honda":
    fps.safety_model = "hondaBosch"
  else:
    fps.safety_model = safety_model_env or "toyota"

  default_safety_param = "73"
  if fps.safety_model == "hondaBosch":
    default_safety_param = str(HondaSafetyFlags.RADARLESS.value | HondaSafetyFlags.BOSCH_LONG.value)
  fps.safety_param = int(os.getenv("FAKE_PANDA_SAFETY_PARAM", default_safety_param))
  fps.alternative_experience = int(os.getenv("FAKE_PANDA_ALT_EXP", "0"))
  fps.ignition = env_bool("FAKE_PANDA_IGNITION", True)

  panda_hz = float(os.getenv("FAKE_PANDA_HZ", "10"))
  periph_hz = float(os.getenv("FAKE_PERIPHERAL_HZ", "2"))
  can_hz = float(os.getenv("FAKE_CAN_HZ", "50"))
  can_speed_kph = float(os.getenv("FAKE_CAN_SPEED_KPH", "0"))
  can_left_blinker = env_bool("FAKE_CAN_LEFT_BLINKER", False)
  can_right_blinker = env_bool("FAKE_CAN_RIGHT_BLINKER", False)

  panda_interval = 1.0 / panda_hz if panda_hz > 0 else 0.1
  periph_interval = 1.0 / periph_hz if periph_hz > 0 else 0.5
  can_interval = 1.0 / can_hz if can_hz > 0 else 0.02

  services = ["pandaStates", "peripheralState"]
  if can_enabled:
    services.append("can")
  pm = messaging.PubMaster(services)

  sendcan_sock = messaging.sub_sock('sendcan', timeout=100)
  sendcan_cp = CANParser('toyota_nodsu_pt_generated', [("STEERING_LKA", 0), ("ACC_CONTROL", 0)], 0)

  sim_steer_angle = 0.0
  sim_speed_kph = can_speed_kph
  lka_active = False

  can_packer = None
  if can_enabled:
    can_dbc = "toyota_nodsu_pt_generated" if can_profile != "honda" else "honda_bosch_radarless_generated"
    can_packer = CANPacker(can_dbc)

  fault_mode = "ON (physics-based)" if fps.eps.faults_enabled else "OFF (perfect car)"
  print(f"[fake_panda] start: pandaType={fps.panda_type}, safetyModel={fps.safety_model}, "
        f"ignition={fps.ignition}, can={can_enabled}, profile={can_profile}, speed={can_speed_kph}kph")
  print(f"[fake_panda] fault simulation: {fault_mode}")
  print(f"[fake_panda] simulated errors: steerFaultTemporary/Permanent, canValid, canTimeout, "
        f"safetyRxChecksInvalid, accFaulted, carFaultedNonCritical, espDisabled, "
        f"vehicleSensorsInvalid, doorOpen, seatbeltUnlatched, parkingBrake, "
        f"steeringPressed, brakeHoldActive, controlsMismatch, pandaFaults")

  last_periph = 0.0
  last_can = 0.0
  frame_idx = 0
  while RUNNING:
    now = time.monotonic()
    now_nanos = time.time_ns()
    dt_can = panda_interval

    controls_allowed = fps.get_current_controls_allowed()
    fps.update(dt_can, controls_allowed, now, sim_speed_kph)

    # === Process openpilot's control commands ===
    sendcan_msgs = messaging.drain_sock(sendcan_sock)
    for m in sendcan_msgs:
      try:
        updated_addrs = set()
        can_data = []
        for c in m.sendcan:
          can_data.append((c.address, bytes(c.dat), c.src))
          updated_addrs.add(c.address)
        if not can_data:
          continue
        sendcan_cp.update([(now_nanos, can_data)])

        # Lateral control: STEERING_LKA (0x2E4)
        if 0x2E4 in updated_addrs:
          steer_req = sendcan_cp.vl["STEERING_LKA"]["STEER_REQUEST"]
          torque_cmd = sendcan_cp.vl["STEERING_LKA"]["STEER_TORQUE_CMD"]
          fps.eps.process_lka_command(torque_cmd, steer_req, now)
          if steer_req:
            lka_active = True
            sim_steer_angle += torque_cmd * 0.002 * dt_can
            sim_steer_angle = max(-450, min(450, sim_steer_angle))

        # Longitudinal control: ACC_CONTROL (0x343)
        if 0x343 in updated_addrs:
          accel_cmd = sendcan_cp.vl["ACC_CONTROL"]["ACCEL_CMD"]
          sim_speed_kph += accel_cmd * dt_can * 3.6
          sim_speed_kph = max(0, min(200, sim_speed_kph))

      except KeyError:
        pass

    # Centering force
    if not lka_active:
      sim_steer_angle *= 0.95
    else:
      sim_steer_angle *= 0.995

    # === Build pandaStates message ===
    panda_msg = messaging.new_message("pandaStates", 1)
    panda_msg.valid = True
    ps = panda_msg.pandaStates[0]
    ps.ignitionLine = fps.ignition
    ps.ignitionCan = fps.ignition
    ps.controlsAllowed = controls_allowed
    ps.pandaType = fps.panda_type
    ps.safetyModel = fps.get_current_safety_model()
    ps.safetyParam = fps.get_current_safety_param()
    ps.alternativeExperience = fps.alternative_experience
    ps.voltage = fps.voltage_mv
    ps.current = fps.current_ma
    ps.powerSaveEnabled = fps.power_save_enabled

    # Panda fault states (from SimulatedPanda)
    ps.heartbeatLost = fps.panda.is_heartbeat_lost()
    ps.safetyRxChecksInvalid = fps.eps.get_steer_sensor_dropout()
    ps.safetyRxInvalid = 1 if fps.eps.get_steer_sensor_dropout() else 0
    ps.safetyTxBlocked = 0
    ps.faultStatus = fps.panda.get_fault_status()
    ps.faults = fps.panda.get_faults()
    ps.uptime = fps.uptime
    ps.interruptLoad = fps.interrupt_load
    ps.harnessStatus = fps.harness_status
    ps.sbu1Voltage = fps.sbu1_voltage
    ps.sbu2Voltage = fps.sbu2_voltage
    ps.spiErrorCount = fps.panda.get_spi_error_count()
    ps.fanPower = 0

    fps.fill_can_state(ps.canState0, 0)
    fps.fill_can_state(ps.canState1, 1)
    fps.fill_can_state(ps.canState2, 2)

    pm.send("pandaStates", panda_msg)

    # === Build peripheralState ===
    if now - last_periph >= periph_interval:
      periph_msg = messaging.new_message("peripheralState")
      periph_msg.valid = True
      periph_msg.peripheralState.pandaType = fps.panda_type
      periph_msg.peripheralState.voltage = fps.voltage_mv
      periph_msg.peripheralState.current = fps.current_ma
      periph_msg.peripheralState.fanSpeedRpm = 1000
      pm.send("peripheralState", periph_msg)
      last_periph = now

    # === Build CAN frames ===
    if can_enabled and (now - last_can >= can_interval):
      if can_profile == "honda":
        can_frames = build_honda_can_frames(can_packer, sim_speed_kph, can_left_blinker, can_right_blinker)
      else:
        # All states from simulated subsystems
        lka_state = fps.eps.get_lka_state()
        eps_torque = fps.eps.get_eps_torque()

        can_frames = build_toyota_can_frames(
          can_packer, sim_speed_kph, can_left_blinker, can_right_blinker,
          frame_idx, sim_steer_angle, lka_active,
          lka_state=lka_state,
          lta_state=1,
          eps_torque=eps_torque,
          driver=fps.driver,
          vehicle=fps.vehicle,
        )

        # Mark that we sent the steer sensor (for dropout detection)
        if not fps.vehicle.is_can_glitch():
          fps.eps.mark_steer_sensor_sent(now)

      pm.send("can", can_list_to_can_capnp(can_frames))
      last_can = now
      frame_idx += 1

    time.sleep(panda_interval)

  print("[fake_panda] stopped")


if __name__ == "__main__":
  main()
