#!/usr/bin/env python3
import os
import time
import ctypes
import select
import threading
import json
import math
import fcntl
import glob

import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.cereal import log
from openpilot.common.params import Params
from openpilot.common.hardware import PC
from openpilot.cereal.services import SERVICE_LIST
from openpilot.common.utils import sudo_write
from openpilot.common.realtime import config_realtime_process, Ratekeeper
from openpilot.common.swaglog import cloudlog
from openpilot.common.gpio import gpiochip_get_ro_value_fd, gpioevent_data

from openpilot.system.sensord.sensors.i2c_sensor import Sensor
from openpilot.system.sensord.sensors.lsm6ds3_accel import LSM6DS3_Accel
from openpilot.system.sensord.sensors.lsm6ds3_gyro import LSM6DS3_Gyro
from openpilot.system.sensord.sensors.lsm6ds3_temp import LSM6DS3_Temp

I2C_BUS_IMU = 1
IMU_PUBLICATION_TIMEOUT = 2.0

def interrupt_loop(sensors: list[tuple[Sensor, str, bool]], event, last_publish: dict[str, float]) -> None:
  pm = messaging.PubMaster([service for sensor, service, interrupt in sensors if interrupt])

  # NOTE: the gyro and accelerometer share an IRQ due to the comma three
  # routing only one GPIO from the LSM to the SOC, but comma 3X and four
  # have two. if we want better timestamps in the future, we can use both.

  # Requesting both edges as the data ready pulse from the lsm6ds sensor is
  # very short (75us) and is mostly detected as falling edge instead of rising.
  # So if it is detected as rising the following falling edge is skipped.
  fd = gpiochip_get_ro_value_fd("sensord", 0, 84)

  # Configure IRQ affinity
  irq_path = "/proc/irq/336/smp_affinity_list"
  if not os.path.exists(irq_path):
    irq_path = "/proc/irq/335/smp_affinity_list"
  if os.path.exists(irq_path):
    sudo_write('1\n', irq_path)

  offset = time.time_ns() - time.monotonic_ns()

  poller = select.poll()
  poller.register(fd, select.POLLIN | select.POLLPRI)
  while not event.is_set():
    events = poller.poll(100)
    if not events:
      cloudlog.error("poll timed out")
      continue
    if not (events[0][1] & (select.POLLIN | select.POLLPRI)):
      cloudlog.error("no poll events set")
      continue

    dat = os.read(fd, ctypes.sizeof(gpioevent_data)*16)
    evd = gpioevent_data.from_buffer_copy(dat)

    cur_offset = time.time_ns() - time.monotonic_ns()
    if abs(cur_offset - offset) > 10 * 1e6:  # ms
      cloudlog.warning(f"time jumped: {cur_offset} {offset}")
      offset = cur_offset
      continue

    ts = evd.timestamp - cur_offset
    for sensor, service, interrupt in sensors:
      if interrupt:
        try:
          evt = sensor.get_event(ts)
          if not sensor.is_data_valid():
            continue
          msg = messaging.new_message(service, valid=True)
          setattr(msg, service, evt)
          pm.send(service, msg)
          last_publish[service] = time.monotonic()
        except Sensor.DataNotReady:
          pass
        except Exception:
          cloudlog.exception(f"Error processing {service}")


def polling_loop(sensor: Sensor, service: str, event: threading.Event) -> None:
  pm = messaging.PubMaster([service])
  rk = Ratekeeper(SERVICE_LIST[service].frequency, print_delay_threshold=None)
  while not event.is_set():
    try:
      evt = sensor.get_event()
      if not sensor.is_data_valid():
        continue
      msg = messaging.new_message(service, valid=True)
      setattr(msg, service, evt)
      pm.send(service, msg)
    except Exception:
      cloudlog.exception(f"Error in {service} polling loop")
    rk.keep_time()

def device_main() -> None:
  config_realtime_process([1, ], 1)

  sensors_cfg = [
    (LSM6DS3_Accel(I2C_BUS_IMU), "accelerometer", True),
    (LSM6DS3_Gyro(I2C_BUS_IMU), "gyroscope", True),
    (LSM6DS3_Temp(I2C_BUS_IMU), "temperatureSensor", False),
  ]

  # Reset sensors
  for sensor, _, _ in sensors_cfg:
    try:
      sensor.reset()
    except Exception:
      cloudlog.exception(f"Error initializing {sensor} sensor")

  # Initialize sensors
  exit_event = threading.Event()
  last_publish = {service: 0.0 for _, service, interrupt in sensors_cfg if interrupt}
  threads = [
    threading.Thread(target=interrupt_loop, args=(sensors_cfg, exit_event, last_publish), daemon=True)
  ]
  for sensor, service, interrupt in sensors_cfg:
    try:
      sensor.init()
      if not interrupt:
        # Start polling thread for sensors without interrupts
        threads.append(threading.Thread(
          target=polling_loop,
          args=(sensor, service, exit_event),
          daemon=True
        ))
    except Exception:
      cloudlog.exception(f"Error initializing {service} sensor")

  try:
    last_publish.update(dict.fromkeys(last_publish, time.monotonic()))
    for t in threads:
      t.start()
    while all(t.is_alive() for t in threads):
      now = time.monotonic()
      stalled = [service for service, stamp in last_publish.items() if now - stamp >= IMU_PUBLICATION_TIMEOUT]
      if stalled:
        cloudlog.error("Sensor publication stalled: %s", ",".join(stalled))
        break
      time.sleep(1)
    else:
      cloudlog.error("Sensor worker exited; stopping sensord for recovery")
  except KeyboardInterrupt:
    pass
  finally:
    exit_event.set()
    for t in threads:
      if t.is_alive():
        t.join()

    for sensor, _, _ in sensors_cfg:
      try:
        sensor.shutdown()
      except Exception:
        cloudlog.exception("Error shutting down sensor")


# Linux I2C ioctl 常量
I2C_SLAVE_FORCE = 0x0706
I2C_RDWR = 0x0707

class I2cMsg(ctypes.Structure):
    _fields_ = [
        ('addr', ctypes.c_uint16),
        ('flags', ctypes.c_uint16),
        ('len', ctypes.c_uint16),
        ('buf', ctypes.POINTER(ctypes.c_ubyte)),
    ]

class I2cRdwrIoctlData(ctypes.Structure):
    _fields_ = [
        ('msgs', ctypes.POINTER(I2cMsg)),
        ('nmsgs', ctypes.c_uint32),
    ]


CH347_USB_VID = "1a86"
CH347_USB_PID = "55db"
CH347_WHO_AM_I_REG = 0x0F
CH347_LSM6_ADDRS = (0x6B, 0x6A)  # 优先 0x6B
CH347_WHO_AM_I_IDS = (0x69, 0x6A)

# 冻结检测阈值
FREEZE_EXIT_THRESHOLD = 8  # 累计8帧冻结 → 尝试USB重置
FREEZE_MAX_REBOUNDS = 2    # USB重置最多尝试次数，超过则退出让manager重启

# IMU 加速度计启动自动校准参数
ACCEL_CALIB_DURATION = 2.0       # 采集时长(秒)
ACCEL_CALIB_RATE = 104           # 采样率(Hz)
ACCEL_CALIB_VARIANCE_MAX = 0.5   # 静态判定阈值：各轴方差超过此值视为车在动，放弃校准
ACCEL_CALIB_GRAVITY = 9.81
ACCEL_CALIB_MIN_SAMPLES = 104    # 至少1秒数据


def rotation_matrix_align(g_from: np.ndarray, g_to: np.ndarray) -> np.ndarray:
  """求旋转矩阵 R，使得 R @ g_from = g_to（Rodrigues 公式）。"""
  g_from_n = g_from / np.linalg.norm(g_from)
  g_to_n = g_to / np.linalg.norm(g_to)
  v = np.cross(g_from_n, g_to_n)
  s = np.linalg.norm(v)
  c = np.dot(g_from_n, g_to_n)
  if s < 1e-8:
    return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
  vx = np.array([[0.0, -v[2], v[1]],
                 [v[2], 0.0, -v[0]],
                 [-v[1], v[0], 0.0]])
  return np.eye(3) + vx + vx @ vx * ((1.0 - c) / (s ** 2))


def calibrate_imu_mounting(sensor) -> np.ndarray:
  """启动时静态校准 IMU 装偏，返回 3x3 旋转矩阵 R。
  车辆静止时采集重力方向，求 R 把 IMU 坐标系转到水平坐标系，
  使得 R @ g_meas ≈ [0, 0, 9.81]。
  每次通电启动都重新采集（不读缓存），校正装偏/温度漂移。
  采集失败（车在动/样本不足）时退回缓存或单位矩阵。"""
  params = Params()
  cloudlog.info("IMU mounting calib: collecting static samples...")
  samples = []
  t_start = time.time()
  while time.time() - t_start < ACCEL_CALIB_DURATION:
    try:
      status = sensor.read_u8(0x1E)
      if status & 0x01:
        b = sensor.read_block(0x28, 6)
        x = Sensor.parse_16bit(b[0], b[1])
        y = Sensor.parse_16bit(b[2], b[3])
        z = Sensor.parse_16bit(b[4], b[5])
        scale = 9.81 * 2.0 / (1 << 15)
        samples.append([y * scale, -x * scale, z * scale])
    except Exception:
      pass
    time.sleep(1.0 / ACCEL_CALIB_RATE)

  def try_cache():
    cached = params.get("ImuMountingCalib")
    if cached is not None:
      try:
        R_cached = np.array(json.loads(cached))
        if R_cached.shape == (3, 3):
          cloudlog.info(f"IMU mounting calib: using cached R={R_cached.tolist()}")
          return R_cached
      except Exception:
        pass
    return np.eye(3)

  if len(samples) < ACCEL_CALIB_MIN_SAMPLES:
    cloudlog.warning(f"IMU mounting calib: not enough samples ({len(samples)}), fallback")
    return try_cache()

  arr = np.array(samples)
  g_meas = np.mean(arr, axis=0)
  variances = np.var(arr, axis=0)
  if np.max(variances) > ACCEL_CALIB_VARIANCE_MAX:
    cloudlog.warning(f"IMU mounting calib: vehicle moving (var={variances.tolist()}), fallback")
    return try_cache()

  # 校准目标：重力在 X 轴（[y,-x,z]重映射后正常安装时重力在X轴，Y朝上横装）
  # 只微调装偏小角度，不做90°大旋转，保持原有坐标系语义
  target = np.array([ACCEL_CALIB_GRAVITY, 0.0, 0.0])
  R = rotation_matrix_align(g_meas, target)
  params.put("ImuMountingCalib", json.dumps(R.tolist()).encode('utf-8'))
  cloudlog.info(f"IMU mounting calib: done. g_meas={g_meas.tolist()}, "
                f"var={variances.tolist()}, R={R.tolist()}")
  return R


def find_ch347_usb_device() -> str | None:
  """通过 VID/PID 动态查找 CH347T 的 USB 设备 sysfs 路径（如 '7-1'）"""
  usb_dir = "/sys/bus/usb/drivers/usb"
  if not os.path.isdir(usb_dir):
    return None
  for entry in os.listdir(usb_dir):
    try:
      entry_path = os.path.join(usb_dir, entry)
      if not os.path.isdir(entry_path):
        continue
      with open(os.path.join(entry_path, "idVendor")) as f:
        vid = f.read().strip()
      with open(os.path.join(entry_path, "idProduct")) as f:
        pid = f.read().strip()
      if vid == CH347_USB_VID and pid == CH347_USB_PID:
        return entry
    except (OSError, ValueError):
      continue
  return None


def usb_rebind_ch347(usb_dev: str) -> bool:
  """USB rebind CH347T：unbind → sleep → bind，重置 USB 芯片恢复通信

  Args:
    usb_dev: USB 设备名，如 '7-1'（从 find_ch347_usb_device 获取）
  Returns:
    True 如果 rebind 成功（设备重新出现在 sysfs）
  """
  usb_dir = "/sys/bus/usb/drivers/usb"
  unbind_path = os.path.join(usb_dir, "unbind")
  bind_path = os.path.join(usb_dir, "bind")

  cloudlog.warning(f"I2C: USB rebinding CH347T ({usb_dev})...")

  # 1. unbind（可能设备已处于 unbind 状态，报错也继续）
  try:
    with open(unbind_path, 'w') as f:
      f.write(usb_dev)
  except OSError as e:
    cloudlog.warning(f"I2C: USB unbind error (may already be unbound): {e}")

  time.sleep(0.1)  # 等待 USB 断开完成（实测 <3ms）

  # 2. bind
  try:
    with open(bind_path, 'w') as f:
      f.write(usb_dev)
  except OSError as e:
    cloudlog.error(f"I2C: USB bind failed: {e}")
    return False

  time.sleep(1.0)  # 等待 USB 重新枚举 + I2C 子设备注册

  # 3. 验证：I2C 总线是否重新出现
  new_bus = find_ch347_i2c_bus()
  if new_bus is not None:
    cloudlog.info(f"I2C: USB rebind succeeded, new I2C bus: /dev/i2c-{new_bus}")
    return True
  else:
    cloudlog.error("I2C: USB rebind completed but I2C bus not found")
    return False


class LinuxI2CLSM6:
  """通过 Linux 标准 I2C 接口 (/dev/i2c-*) 访问 LSM6DS3"""
  def __init__(self, bus_num: int) -> None:
    self.bus_num = bus_num
    self.dev_path = f"/dev/i2c-{bus_num}"
    self.fd = -1
    self.addr = None
    self.source = None

  def _i2c_rdwr(self, write_bytes: list[int], read_len: int) -> bytes:
    """使用 I2C_RDWR ioctl 做组合写-读操作（原子操作，一次 START + STOP）"""
    wbuf = (ctypes.c_ubyte * len(write_bytes))(*write_bytes)
    rbuf = (ctypes.c_ubyte * read_len)()

    msgs = (I2cMsg * 2)()

    msgs[0].addr = self.addr
    msgs[0].flags = 0  # I2C_M_WR = 0
    msgs[0].len = len(write_bytes)
    msgs[0].buf = wbuf

    msgs[1].addr = self.addr
    msgs[1].flags = 1  # I2C_M_RD = 1
    msgs[1].len = read_len
    msgs[1].buf = rbuf

    ioctl_data = I2cRdwrIoctlData()
    ioctl_data.msgs = msgs
    ioctl_data.nmsgs = 2

    fcntl.ioctl(self.fd, I2C_RDWR, ioctl_data)

    return bytes(rbuf)

  def _i2c_write(self, write_bytes: list[int]) -> None:
    """使用 I2C_RDWR ioctl 做纯写操作"""
    wbuf = (ctypes.c_ubyte * len(write_bytes))(*write_bytes)

    msgs = (I2cMsg * 1)()
    msgs[0].addr = self.addr
    msgs[0].flags = 0
    msgs[0].len = len(write_bytes)
    msgs[0].buf = wbuf

    ioctl_data = I2cRdwrIoctlData()
    ioctl_data.msgs = msgs
    ioctl_data.nmsgs = 1

    fcntl.ioctl(self.fd, I2C_RDWR, ioctl_data)

  def read_u8(self, reg: int) -> int:
    return self._i2c_rdwr([reg], 1)[0]

  def write_u8(self, reg: int, val: int) -> None:
    self._i2c_write([reg, val])

  def open(self) -> None:
    cloudlog.info(f"I2C: Opening {self.dev_path}...")
    self.fd = os.open(self.dev_path, os.O_RDWR)
    cloudlog.info(f"I2C: Opened {self.dev_path}, fd={self.fd}")

    # 检测 LSM6DS3
    detected_sensors = []
    for _ in range(8):
      for addr in CH347_LSM6_ADDRS:
        try:
          self.addr = addr

          who = self.read_u8(CH347_WHO_AM_I_REG)
          if who in CH347_WHO_AM_I_IDS:
            detected_sensors.append((addr, who))
            self.source = log.SensorEventData.SensorSource.lsm6ds3trc if who == 0x6A else log.SensorEventData.SensorSource.lsm6ds3
            cloudlog.info(f"I2C LSM6DS3 detected at addr=0x{addr:02X}, who=0x{who:02X}")
            return
        except Exception:
          continue
      time.sleep(0.02)

    if detected_sensors:
      cloudlog.error(f"I2C LSM6DS3 detected but WHO_AM_I mismatch: {detected_sensors}")
    else:
      cloudlog.error(f"I2C LSM6DS3 not detected on any of these addresses: {CH347_LSM6_ADDRS}")
    self.close()
    raise OSError("I2C LSM6DS3 not detected on 0x6A/0x6B")

  def init_sensor(self) -> None:
    # Reset and configure accel+gyro at 104Hz, +-2g / +-245dps.
    self.write_u8(0x12, 0x01)   # CTRL3_C: SW_RESET
    time.sleep(0.1)
    # IF_INC(bit2)=1: 寄存器地址自动递增（多字节读取必须）
    # BDU(bit6)=1: 输出寄存器锁存，防止读到半新半旧的数据
    self.write_u8(0x12, 0x44)
    # Accel: 104Hz ODR, +-2g full scale
    self.write_u8(0x10, 0x40)
    # Gyro: 104Hz ODR, +-245dps full scale
    self.write_u8(0x11, 0x40)

  def soft_reset_sensor(self) -> None:
    """软复位 LSM6DS3 并重新配置（~100ms）"""
    self.init_sensor()

  def read_block(self, start_reg: int, length: int) -> bytes:
    """连续读取寄存器（利用 IF_INC 自动递增）"""
    return self._i2c_rdwr([start_reg], length)

  def close(self) -> None:
    if self.fd >= 0:
      try:
        self.write_u8(0x10, 0x00)
        self.write_u8(0x11, 0x00)
      except Exception:
        pass
      os.close(self.fd)
      self.fd = -1

  def shutdown(self) -> None:
    self.close()


def find_ch347_i2c_bus() -> int | None:
  """查找 CH347 驱动创建的 I2C 总线编号"""
  # 优先从环境变量获取
  env_bus = os.getenv("SENSORD_I2C_BUS")
  if env_bus is not None:
    try:
      bus_num = int(env_bus)
      if os.path.exists(f"/dev/i2c-{bus_num}"):
        cloudlog.info(f"I2C bus from env: /dev/i2c-{bus_num}")
        return bus_num
    except ValueError:
      pass

  # 扫描 /sys/bus/i2c 查找 CH347 创建的总线
  if os.path.isdir("/sys/bus/i2c/devices"):
    for bus_dir in sorted(glob.glob("/sys/bus/i2c/devices/i2c-*")):
      try:
        bus_name = ""
        name_file = os.path.join(bus_dir, "name")
        if os.path.exists(name_file):
          with open(name_file) as f:
            bus_name = f.read().strip()

        bus_num = int(os.path.basename(bus_dir).replace("i2c-", ""))

        if "ch347" in bus_name.lower():
          cloudlog.info(f"Found CH347 I2C bus: /dev/i2c-{bus_num} (name={bus_name})")
          return bus_num
      except (ValueError, OSError):
        continue

  # 回退：尝试所有 I2C 总线，看哪个上面有 LSM6DS3
  cloudlog.warning("CH347 I2C bus not found by name, scanning all buses for LSM6DS3...")
  for dev_path in sorted(glob.glob("/dev/i2c-*")):
    try:
      bus_num = int(os.path.basename(dev_path).replace("i2c-", ""))
      fd = os.open(dev_path, os.O_RDWR)
      try:
        for addr in CH347_LSM6_ADDRS:
          try:
            fcntl.ioctl(fd, I2C_SLAVE_FORCE, addr)
            # 尝试读 WHO_AM_I
            wbuf = (ctypes.c_ubyte * 1)(0x0F)  # WHO_AM_I reg
            rbuf = (ctypes.c_ubyte * 1)()
            msgs = (I2cMsg * 2)()
            msgs[0].addr = addr
            msgs[0].flags = 0
            msgs[0].len = 1
            msgs[0].buf = wbuf
            msgs[1].addr = addr
            msgs[1].flags = 1
            msgs[1].len = 1
            msgs[1].buf = rbuf
            ioctl_data = I2cRdwrIoctlData()
            ioctl_data.msgs = msgs
            ioctl_data.nmsgs = 2
            fcntl.ioctl(fd, I2C_RDWR, ioctl_data)
            if rbuf[0] in CH347_WHO_AM_I_IDS:
              cloudlog.info(f"Found LSM6DS3 on /dev/i2c-{bus_num} addr=0x{addr:02X}")
              return bus_num
          except Exception:
            continue
      finally:
        os.close(fd)
    except (OSError, ValueError):
      continue

  return None


def i2c_loop(bus_num: int, event: threading.Event) -> None:
  sensor = LinuxI2CLSM6(bus_num)
  pm = messaging.PubMaster(["accelerometer", "gyroscope", "temperatureSensor"])
  rk = Ratekeeper(104, print_delay_threshold=None)  # 104Hz 匹配传感器配置
  temp_ticks = 0
  last_log_t = 0.0
  last_acc_v = None
  last_gyro_v = None
  consecutive_errors = 0
  stale_log_t = 0.0

  # 冻结检测状态
  last_acc_raw = None
  last_gyro_raw = None
  freeze_counter = 0
  freeze_log_t = 0.0
  rebind_count = 0
  freeze_freq_counter = 0
  freeze_freq_window_t = 0.0

  # 打开传感器（失败时重试最多10次）
  open_retry = 0
  max_open_retries = 10
  while open_retry < max_open_retries:
    try:
      sensor.open()
      break
    except OSError as e:
      open_retry += 1
      if open_retry < max_open_retries:
        cloudlog.warning(f"I2C: sensor.open() failed ({open_retry}/{max_open_retries}): {e}, retrying in 2s...")
        time.sleep(2)
      else:
        raise OSError(f"I2C: sensor.open() failed after {max_open_retries} retries: {e}")

  sensor.init_sensor()
  cloudlog.info(f"Using I2C backend: /dev/i2c-{bus_num}")

  # 启动时自动校准 IMU 装偏：求旋转矩阵把 IMU 坐标系转到水平坐标系
  # 车辆静止时采集2秒重力方向，求 R 使得 R @ g_meas ≈ [9.81, 0, 0]
  imu_calib_R = calibrate_imu_mounting(sensor)
  cloudlog.info(f"IMU mounting rotation matrix applied: {imu_calib_R.tolist()}")

  try:
    while not event.is_set():
      i2c_error = False
      last_i2c_errno = None
      fresh_acc = None
      fresh_gyro = None
      fresh_acc_raw = None
      fresh_gyro_raw = None

      # 1. 读取 STATUS_REG (0x1E)
      #    bit0=XLDA(加速度计数据就绪), bit1=GDA(陀螺仪数据就绪)
      try:
        status = sensor.read_u8(0x1E)
      except OSError as e:
        i2c_error = True
        last_i2c_errno = e.errno
        status = 0

      # 2. 读取加速度计
      if status & 0x01:
        try:
          fresh_acc_raw = sensor.read_block(0x28, 6)
          x = Sensor.parse_16bit(fresh_acc_raw[0], fresh_acc_raw[1])
          y = Sensor.parse_16bit(fresh_acc_raw[2], fresh_acc_raw[3])
          z = Sensor.parse_16bit(fresh_acc_raw[4], fresh_acc_raw[5])
          scale = 9.81 * 2.0 / (1 << 15)
          fresh_acc = [y * scale, -x * scale, z * scale]
          # 应用装偏校准旋转矩阵，把 IMU 坐标系转正到水平坐标系
          fresh_acc = (imu_calib_R @ np.array(fresh_acc)).tolist()
          last_acc_v = fresh_acc
        except OSError as e:
          i2c_error = True
          last_i2c_errno = e.errno

      # 3. 读取陀螺仪
      if status & 0x02:
        try:
          fresh_gyro_raw = sensor.read_block(0x22, 6)
          x = Sensor.parse_16bit(fresh_gyro_raw[0], fresh_gyro_raw[1])
          y = Sensor.parse_16bit(fresh_gyro_raw[2], fresh_gyro_raw[3])
          z = Sensor.parse_16bit(fresh_gyro_raw[4], fresh_gyro_raw[5])
          scale = (8.75 / 1000.0) * (math.pi / 180.0)
          fresh_gyro = [y * scale, -x * scale, z * scale]
          # 应用装偏校准旋转矩阵，把 IMU 坐标系转正到水平坐标系（与加速度计同一旋转矩阵）
          fresh_gyro = (imu_calib_R @ np.array(fresh_gyro)).tolist()
          last_gyro_v = fresh_gyro
        except OSError as e:
          i2c_error = True
          last_i2c_errno = e.errno

      # 4. 更新错误计数
      if i2c_error:
        consecutive_errors += 1
      else:
        consecutive_errors = 0

      # ========== 5. 冻结检测 ==========
      # 冻结：读到了数据但和上一帧完全一样 → 传感器芯片卡死
      # 解冻确认：读到了数据且和上一帧不同 → 传感器确实在产出新数据
      # I2C 错误（没读到数据）：既不能判冻结也不能判解冻 → 不动 freeze_counter
      #   这很关键：CH347T 死锁时典型表现是"隔帧失败"（I2C错误帧+死数据帧交替），
      #   旧代码在 I2C 错误帧会把 counter 归零，导致永远到不了阈值。
      acc_frozen = (fresh_acc_raw is not None and fresh_acc_raw == last_acc_raw)
      gyro_frozen = (fresh_gyro_raw is not None and fresh_gyro_raw == last_gyro_raw)
      any_frozen = acc_frozen or gyro_frozen
      acc_unfrozen = (fresh_acc_raw is not None and last_acc_raw is not None and fresh_acc_raw != last_acc_raw)
      gyro_unfrozen = (fresh_gyro_raw is not None and last_gyro_raw is not None and fresh_gyro_raw != last_gyro_raw)
      any_unfrozen = acc_unfrozen or gyro_unfrozen

      if any_frozen:
        freeze_counter += 1
        current_t = time.time()

        # 连续3帧以上才报冻结（1-2帧相同可能是CH347T间歇读取/噪声）
        if freeze_counter >= 3:
          # 冻结诊断（第3帧和第7帧做详细诊断）
          if freeze_counter == 3 or freeze_counter == 7:
            who_ok = False
            try:
              who = sensor.read_u8(0x0F)
              who_ok = who in CH347_WHO_AM_I_IDS
            except OSError:
              who = -1

            if i2c_error or not who_ok:
              fault = "CH347T"
              detail = f"I2C comm failed, WHO=0x{who:02X}" if not who_ok else f"I2C error"
            else:
              fault = "LSM6DS3"
              try:
                ctrl3 = sensor.read_u8(0x12)
                ctrl1 = sensor.read_u8(0x10)
                ctrl2 = sensor.read_u8(0x11)
                detail = f"WHO=0x{who:02X} CTRL3=0x{ctrl3:02X} CTRL1=0x{ctrl1:02X} CTRL2=0x{ctrl2:02X}"
              except OSError as e:
                detail = f"WHO=0x{who:02X}, diag read failed: {e}"

            cloudlog.error(f"I2C: FREEZE fault={fault} freeze={freeze_counter} {detail}")

          current_t_diag = time.time()
          if current_t_diag - freeze_log_t >= 1.0:
            cloudlog.warning(f"I2C: Data frozen! freeze_counter={freeze_counter}, "
                             f"acc_frozen={acc_frozen}, gyro_frozen={gyro_frozen}, "
                             f"i2c_error={i2c_error}")
            freeze_log_t = current_t_diag
      elif any_unfrozen:
        # 读到了不同的数据 → 确认解冻
        if freeze_counter > 0:
          # 累积频率统计：60秒内冻结次数
          now = time.time()
          if now - freeze_freq_window_t > 60.0:
            freeze_freq_counter = 0
            freeze_freq_window_t = now
          freeze_freq_counter += 1
          if freeze_freq_counter >= 5:
            cloudlog.warning(f"I2C: CH347T intermittent freeze detected "
                             f"({freeze_freq_counter} times in 60s), check hardware")
            freeze_freq_counter = 0
          cloudlog.info(f"I2C: Data unfrozen after {freeze_counter} frames")
        freeze_counter = 0
      # else: I2C 错误，没读到数据 → 不改 freeze_counter（可能冻结也可能短暂抖动）

      # ========== 6. 冻结恢复（USB rebind 重置 CH347T 芯片） ==========
      if freeze_counter >= FREEZE_EXIT_THRESHOLD:
        rebind_count += 1
        if rebind_count <= FREEZE_MAX_REBOUNDS:
          cloudlog.error(f"I2C: Data frozen for {freeze_counter} frames, "
                         f"attempting USB rebind ({rebind_count}/{FREEZE_MAX_REBOUNDS})")
          # 找 CH347T 的 USB 设备路径（动态查找，不写死）
          usb_dev = find_ch347_usb_device()
          if usb_dev and usb_rebind_ch347(usb_dev):
            # rebind 成功 → 重新找 I2C 总线、重新打开传感器
            new_bus = find_ch347_i2c_bus()
            if new_bus is not None:
              try:
                sensor.close()
                sensor = LinuxI2CLSM6(new_bus)
                sensor.open()
                sensor.init_sensor()
                time.sleep(0.2)  # 等 LSM6DS3 软复位完成

                # 验证：读两帧数据，确认 LSM6DS3 真的在输出新值
                test1 = sensor.read_block(0x22, 6)  # 读 gyro
                time.sleep(0.1)
                test2 = sensor.read_block(0x22, 6)
                if test1 == test2:
                  cloudlog.error(f"I2C: LSM6DS3 still frozen after rebind (data identical), exiting")
                  sensor.close()
                  raise OSError("LSM6DS3 not recovered after USB rebind")

                # 验证通过 → 重置所有状态
                freeze_counter = 0
                consecutive_errors = 0
                rebind_count = 0
                last_acc_raw = None
                last_gyro_raw = None
                last_acc_v = None
                last_gyro_v = None
                cloudlog.info(f"I2C: Sensor recovered after USB rebind, new bus=/dev/i2c-{new_bus}")
                continue
              except OSError:
                raise  # 退出让 manager 重启
              except Exception as e:
                cloudlog.error(f"I2C: Failed to reopen sensor after USB rebind: {e}")
          else:
            cloudlog.error(f"I2C: USB rebind failed (usb_dev={usb_dev})")
        # rebind 次数用完或 rebind 失败 → 退出让 manager 重启进程
        cloudlog.error(f"I2C: Data frozen for {freeze_counter} frames, "
                       f"rebind attempts exhausted ({rebind_count}/{FREEZE_MAX_REBOUNDS}), exiting")
        raise OSError(f"I2C: sensor data frozen for {freeze_counter} frames, process restart required")

      # 保存原始 bytes 供下一帧比较
      if fresh_acc_raw is not None:
        last_acc_raw = fresh_acc_raw
      if fresh_gyro_raw is not None:
        last_gyro_raw = fresh_gyro_raw

      # ========== 7. 发送消息 ==========
      # 短暂冻结(<4帧≈40ms)：发上一帧有效数据(stale)，避免 sensorsOK 误判导致方向盘脱手
      # 持续冻结(>=4帧)：断流让 sensorsOK 变 False，系统降级接管，避免污染 torqued 参数
      # I2C 短暂抖动时发上一帧有效数据（stale），避免 locationd 误判传感器死亡
      FROZEN_STALE_THRESHOLD = 4
      serious_frozen = any_frozen and freeze_counter >= FROZEN_STALE_THRESHOLD
      if serious_frozen:
        fresh_acc = None
        fresh_gyro = None
      should_send_stale = i2c_error or (any_frozen and not serious_frozen)

      # 加速度计
      acc_to_send = fresh_acc if fresh_acc is not None else (last_acc_v if should_send_stale else None)
      if acc_to_send is not None:
        msg = messaging.new_message("accelerometer", valid=True)
        msg.accelerometer.source = sensor.source
        msg.accelerometer.timestamp = msg.logMonoTime
        acc = msg.accelerometer.init("acceleration")
        acc.v = acc_to_send
        pm.send("accelerometer", msg)

      # 陀螺仪
      gyro_to_send = fresh_gyro if fresh_gyro is not None else (last_gyro_v if should_send_stale else None)
      if gyro_to_send is not None:
        msg = messaging.new_message("gyroscope", valid=True)
        msg.gyroscope.source = sensor.source
        msg.gyroscope.timestamp = msg.logMonoTime
        gyro = msg.gyroscope.init("gyroUncalibrated")
        gyro.v = gyro_to_send
        pm.send("gyroscope", msg)

      # 8. 容错日志
      if i2c_error:
        current_t = time.time()
        if current_t - stale_log_t >= 1.0:
          cloudlog.warning(f"I2C: I2C error, sending stale data (consecutive={consecutive_errors}, errno={last_i2c_errno})")
          stale_log_t = current_t
      elif any_frozen and not serious_frozen:
        current_t = time.time()
        if current_t - stale_log_t >= 1.0:
          cloudlog.warning(f"I2C: Data frozen briefly, sending stale (freeze_counter={freeze_counter})")
          stale_log_t = current_t
      elif serious_frozen:
        current_t = time.time()
        if current_t - stale_log_t >= 1.0:
          cloudlog.warning(f"I2C: Data frozen seriously, NOT sending (freeze_counter={freeze_counter})")
          stale_log_t = current_t

      # 9. 温度读取
      temp_ticks += 1
      if temp_ticks >= 10:
        temp_ticks = 0
        try:
          tb = sensor.read_block(0x20, 2)
          raw_t = Sensor.parse_16bit(tb[0], tb[1])
          tscale = 16.0 if sensor.source == log.SensorEventData.SensorSource.lsm6ds3 else 256.0

          msg = messaging.new_message("temperatureSensor", valid=True)
          msg.temperatureSensor.source = sensor.source
          msg.temperatureSensor.timestamp = msg.logMonoTime
          msg.temperatureSensor.temperature = 25 + (raw_t / tscale)
          pm.send("temperatureSensor", msg)
        except OSError:
          pass

      # 10. 调试日志
      current_t = time.time()
      if current_t - last_log_t >= 1.0:
        if serious_frozen:
          # 判断故障点：i2c_error 或 WHO_AM_I 失败 → CH347T，否则 → LSM6DS3
          try:
            who = sensor.read_u8(0x0F)
            who_ok = who in CH347_WHO_AM_I_IDS
          except OSError:
            who_ok = False
          fault = "CH347T" if (i2c_error or not who_ok) else "LSM6DS3"
          print(f"[sensord] ❌ FROZEN! fault={fault} freeze={freeze_counter}, data halted, waiting rebind...", flush=True)
        elif last_acc_v:
          freeze_tag = f" freeze={freeze_counter}" if freeze_counter > 0 else ""
          print(f"[sensord] ACC: [{last_acc_v[0]:9.4f}, {last_acc_v[1]:9.4f}, {last_acc_v[2]:9.4f}] m/s2{freeze_tag}", flush=True)
          if last_gyro_v:
            print(f"[sensord] GYRO: [{last_gyro_v[0]:9.5f}, {last_gyro_v[1]:9.5f}, {last_gyro_v[2]:9.5f}] rad/s", flush=True)
        last_log_t = current_t

      rk.keep_time()
  finally:
    sensor.shutdown()


def ch347_main() -> None:
  config_realtime_process([1, ], 1)

  # 等待 I2C 总线就绪（最多等待30秒）
  max_wait_seconds = 30
  bus_num = None

  for i in range(max_wait_seconds):
    bus_num = find_ch347_i2c_bus()
    if bus_num is not None:
      cloudlog.info(f"CH347 I2C bus detected after {i} seconds: /dev/i2c-{bus_num}")
      break

    if i < max_wait_seconds - 1:
      cloudlog.warning(f"CH347 I2C bus not found, waiting... ({i+1}/{max_wait_seconds})")
      time.sleep(1)

  if bus_num is None:
    cloudlog.error("CH347 I2C bus not found after waiting 30 seconds.")
    cloudlog.error("Please install AYSTARIK driver: sudo bash install_ch347_vcp.sh")
    cloudlog.error("Or check: ls /dev/i2c-* && lsmod | grep ch347")
    return

  # 检测到设备后短暂等待
  cloudlog.info(f"I2C bus ready, waiting 1s...")
  time.sleep(1)

  exit_event = threading.Event()
  try:
    i2c_loop(bus_num, exit_event)
  except KeyboardInterrupt:
    cloudlog.info("sensord interrupted by user")
  except OSError as e:
    cloudlog.exception(f"I2C error: {e}")
    cloudlog.error("I2C backend failed. Please check device connection and driver.")
  except Exception as e:
    cloudlog.exception(f"I2C backend failed with unexpected error: {e}")


def main() -> None:
  if PC:
    ch347_main()
  else:
    device_main()


if __name__ == "__main__":
  main()
