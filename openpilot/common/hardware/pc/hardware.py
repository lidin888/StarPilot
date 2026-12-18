import glob
import os
import re
import subprocess

from openpilot.cereal import log
from openpilot.common.hardware.base import HardwareBase, ThermalConfig, ThermalZone


class _AmdGpuZone(ThermalZone):
  # amdgpu 驱动通过 /sys/class/drm/card*/device/hwmon/... 暴露 edge 温度(单位 1/1000 °C)
  # base.ThermalZone 默认在 /sys/devices/virtual/thermal/thermal_zone* 找 name,amdgpu 节点不在那里,
  # 所以子类直接持有路径并重写 read()。
  def __init__(self, edge_path: str):
    super().__init__(name="amdgpu")
    self._edge_path = edge_path

  def read(self) -> float:
    try:
      return int(open(self._edge_path).read()) / 1000.0
    except OSError:
      return 0.0

class HardwarePc(HardwareBase):
  def get_device_type(self):
    recorded = os.getenv("SP_REPLAY_DEVICE_TYPE", "")
    if (os.getenv("SP_HOST_RUNTIME") == "1" and recorded in ("tici", "tizi", "mici") and
        re.fullmatch(r"replay-[A-Za-z0-9_-]{1,48}", os.getenv("OPENPILOT_PREFIX", ""))):
      return recorded
    return "pc"

  def get_network_type(self):
    # some stuff is gated on wifi, so just assume for now
    return log.DeviceState.NetworkType.wifi

  def shutdown(self):
    print("SHUTDOWN!")

  def power_off_now(self) -> None:
    # 上游约定：shutdown()/reboot() 在 PC 上保持空实现（设置页关机/重启只停 openpilot）。
    # 真正断电由 power_off_now() 提供，仅供「P 挡按键关机」这类必须真断电的路径使用。
    self._system_power("poweroff")

  @staticmethod
  def _system_power(action: str) -> None:
    """下发电源命令，两条路径都失败只记录日志，不抛异常（调用方多在关机路径上）。"""
    # 函数内导入：swaglog 的初始化链会 import 本模块（hw.Paths），模块级导入 swaglog 会循环
    from openpilot.common.swaglog import cloudlog

    for cmd in (["sudo", "-n", action], ["systemctl", action]):
      cmd_str = " ".join(cmd)
      try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=15, start_new_session=True)
      except (OSError, subprocess.SubprocessError) as e:
        cloudlog.error(f"pc power: {cmd_str} failed: {e}")
        continue
      if r.returncode == 0:
        cloudlog.warning(f"pc power: {action} executed via {cmd_str}")
        return
      cloudlog.error(f"pc power: {cmd_str} failed: {r.stderr.strip()}")

  def get_thermal_config(self):
    # PC 平台没有 SoC 温区,默认 ThermalConfig() 让 hardwared 上报 maxTempC=0、UI 一直显示 0°C。
    # 真实取数:CPU 走 acpitz(主板 ACPI 温区),GPU 走 amdgpu 驱动的 DRM hwmon edge 温度。
    cfg = ThermalConfig()

    if os.path.isdir("/sys/devices/virtual/thermal"):
      try:
        cfg.cpu = [ThermalZone(name="acpitz")]
      except Exception:
        pass

    # 找 amdgpu hwmon(可能有多张卡;取第一张 amdgpu 节点的 edge 温度)
    for d in glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*"):
      name_path = os.path.join(d, "name")
      edge_path = os.path.join(d, "temp1_input")
      try:
        if os.path.isfile(name_path) and open(name_path).read().strip() == "amdgpu" and os.path.isfile(edge_path):
          cfg.gpu = [_AmdGpuZone(edge_path)]
          break
      except OSError:
        continue
    return cfg
