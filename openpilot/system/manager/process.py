import glob
import importlib
import os
import signal
import time
import subprocess
import threading
from collections.abc import Callable, ValuesView
from abc import ABC, abstractmethod
from multiprocessing import Process

from setproctitle import setproctitle

from openpilot.cereal import log
from opendbc.car.structs import car
from openpilot.common.basedir import BASEDIR
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.system import sentry


def launcher(proc: str, name: str) -> None:
  sentry.init()
  sentry.set_tag("daemon", name)
  try:
    # import the process
    mod = importlib.import_module(proc)

    # rename the process
    setproctitle(proc)

    # add daemon name tag to logs
    cloudlog.bind(daemon=name)

    # exec the process
    mod.main()
  except KeyboardInterrupt:
    cloudlog.warning(f"child {proc} got SIGINT")
  except Exception:
    # can't install the crash handler because sys.excepthook doesn't play nice
    # with threads, so catch it here.
    cloudlog.exception("crash")
    sentry.capture_exception()
    sentry.flush()
    raise


def nativelauncher(pargs: list[str], cwd: str, name: str) -> None:
  os.environ['MANAGER_DAEMON'] = name

  # exec the process
  os.chdir(cwd)
  os.execvp(pargs[0], pargs)


def join_process(process: Process, timeout: float) -> None:
  # Process().join(timeout) will hang due to a python 3 bug: https://bugs.python.org/issue28382
  # We have to poll the exitcode instead
  t = time.monotonic()
  while time.monotonic() - t < timeout and process.exitcode is None:
    time.sleep(0.001)


class ManagerProcess(ABC):
  daemon = False
  sigkill = False
  should_run: Callable[[bool, Params, car.CarParams], bool]
  proc: Process | None = None
  enabled = True
  name = ""
  shutting_down = False
  stop_requested_at: float | None = None

  @abstractmethod
  def start(self) -> None:
    pass

  def stop(self, retry: bool = True, block: bool = True, sig: signal.Signals | None = None) -> int | None:
    if self.proc is None:
      return None

    if self.proc.exitcode is None:
      if not self.shutting_down:
        cloudlog.info(f"killing {self.name}")
        if sig is None:
          sig = signal.SIGKILL if self.sigkill else signal.SIGINT
        self.signal(sig)
        self.shutting_down = True
        self.stop_requested_at = time.monotonic()

      if not block:
        if retry and self.stop_requested_at is not None and time.monotonic() - self.stop_requested_at >= 5:
          self.signal(signal.SIGKILL)
        return None

      join_process(self.proc, 5)

      # If process failed to die send SIGKILL
      if self.proc.exitcode is None and retry:
        cloudlog.info(f"killing {self.name} with SIGKILL")
        self.signal(signal.SIGKILL)
        self.proc.join()

    ret = self.proc.exitcode
    cloudlog.info(f"{self.name} is dead with {ret}")

    if self.proc.exitcode is not None:
      self.shutting_down = False
      self.stop_requested_at = None
      self.proc = None

    return ret

  def signal(self, sig: int) -> None:
    if self.proc is None:
      return

    # Don't signal if already exited
    if self.proc.exitcode is not None and self.proc.pid is not None:
      return

    # Can't signal if we don't have a pid
    if self.proc.pid is None:
      return

    cloudlog.info(f"sending signal {sig} to {self.name}")
    os.kill(self.proc.pid, sig)

  def get_process_state_msg(self):
    state = log.ManagerState.ProcessState.new_message()
    state.name = self.name
    if self.proc:
      state.running = self.proc.is_alive()
      state.shouldBeRunning = self.proc is not None and not self.shutting_down
      state.pid = self.proc.pid or 0
      state.exitCode = self.proc.exitcode or 0
    return state


class NativeProcess(ManagerProcess):
  def __init__(self, name, cwd, cmdline, should_run, enabled=True, sigkill=False):
    self.name = name
    self.cwd = cwd
    self.cmdline = cmdline
    self.should_run = should_run
    self.enabled = enabled
    self.sigkill = sigkill
    self.launcher = nativelauncher

  def start(self) -> None:
    # In case we only tried a non blocking stop we need to stop it before restarting
    if self.shutting_down:
      self.stop(block=False)

    if self.proc is not None:
      return

    cwd = os.path.join(BASEDIR, self.cwd)
    cloudlog.info(f"starting process {self.name}")
    self.proc = Process(name=self.name, target=self.launcher, args=(self.cmdline, cwd, self.name))
    self.proc.start()
    self.shutting_down = False


class PythonProcess(ManagerProcess):
  def __init__(self, name, module, should_run, enabled=True, sigkill=False, restart_on_exit=False):
    self.name = name
    self.module = module
    self.should_run = should_run
    self.enabled = enabled
    self.sigkill = sigkill
    self.launcher = launcher
    self.restart_on_exit = restart_on_exit
    self.restart_failures = 0
    self.restart_at = 0.0
    self.started_at = 0.0

  def recover(self) -> bool:
    if not self.restart_on_exit or self.proc is None or self.shutting_down:
      return True
    now = time.monotonic()
    if self.proc.exitcode is None:
      if now - self.started_at >= 60.0:
        self.restart_failures = 0
      return True
    if self.restart_at == 0.0:
      self.restart_failures = min(self.restart_failures + 1, 6)
      self.restart_at = now + min(2 ** (self.restart_failures - 1), 30)
      cloudlog.warning(f"{self.name} exited with {self.proc.exitcode}; restarting in {self.restart_at - now:.0f}s")
    if now < self.restart_at:
      return False
    self.proc.join()
    self.proc = None
    self.restart_at = 0.0
    return True

  def stop(self, retry=True, block=True, sig=None):
    self.restart_failures = 0
    self.restart_at = 0.0
    return super().stop(retry=retry, block=block, sig=sig)

  def start(self) -> None:
    # In case we only tried a non blocking stop we need to stop it before restarting
    if self.shutting_down:
      self.stop(block=False)

    if self.proc is not None:
      return

    cloudlog.info(f"starting python {self.module}")
    self.proc = Process(name=self.name, target=self.launcher, args=(self.module, self.name))
    self.proc.start()
    self.started_at = time.monotonic()
    self.shutting_down = False


class DaemonProcess(ManagerProcess):
  """Python process that has to stay running across manager restart.
  This is used for athena so you don't lose SSH access when restarting manager."""
  def __init__(self, name, module, param_name, enabled=True):
    self.name = name
    self.module = module
    self.param_name = param_name
    self.enabled = enabled
    self.params = None

  @staticmethod
  def should_run(started: bool, params: Params, CP: car.CarParams, /) -> bool:
    return True

  def start(self) -> None:
    if self.params is None:
      self.params = Params()

    pid = self.params.get(self.param_name)
    if pid is not None:
      try:
        os.kill(int(pid), 0)
        with open(f'/proc/{pid}/cmdline') as f:
          if self.module in f.read():
            # daemon is running
            return
      except (OSError, FileNotFoundError):
        # process is dead
        pass

    cloudlog.info(f"starting daemon {self.name}")
    proc = subprocess.Popen(['python', '-m', self.module],
                               stdin=open('/dev/null'),
                               stdout=open('/dev/null', 'w'),
                               stderr=open('/dev/null', 'w'),
                               preexec_fn=os.setpgrp)

    self.params.put(self.param_name, proc.pid, block=True)

  def stop(self, retry=True, block=True, sig=None) -> None:
    pass


# ---- GPU daemon crash-loop breaker -------------------------------------------------------------
# Restarting a dead daemon immediately is right for CPU daemons and wrong for the one that owns the
# GPU: every restart re-runs the model load, and when the GPU is already sick the driver
# answers with a full device reset (MODE2). On an iGPU that reset takes the display engine with it,
# so a handful of restarts ends with a wedged GPU and a frozen desktop. So for GPU daemons: back off
# after a crash, and give up entirely after a few. Stopping the session (offroad) or restarting
# openpilot is an explicit retry and clears the state.
CRASH_LOOP_GATED_PROCS = ("modeld",)
CRASH_BACKOFF_S = (0.0, 5.0, 15.0, 30.0, 60.0)   # wait before restart #1, #2, ... (last one repeats)
CRASH_GIVE_UP_AFTER = 5                          # crashes within one session before giving up
CRASH_FORGET_S = 600.0                           # crashes older than this stop counting
CRASH_HEALTHY_S = 120.0                          # a run this long clears the history

_crash_lock = threading.Lock()
_crash_times: dict[str, list[float]] = {}
_crash_next_start: dict[str, float] = {}
_crash_gave_up: dict[str, int] = {}
_crash_alive_since: dict[str, float] = {}


def _crash_state_reset(name: str) -> None:
  with _crash_lock:
    _crash_times.pop(name, None)
    _crash_next_start.pop(name, None)
    _crash_gave_up.pop(name, None)
    _crash_alive_since.pop(name, None)


def _note_gpu_crash(name: str) -> tuple[bool, float, int]:
  """Record one crash. Returns (may_restart, delay_s, crash_count)."""
  now = time.monotonic()
  with _crash_lock:
    times = [t for t in _crash_times.get(name, []) if now - t < CRASH_FORGET_S]
    times.append(now)
    _crash_times[name] = times
    count = len(times)
    if count >= CRASH_GIVE_UP_AFTER:
      _crash_gave_up[name] = count
      return False, 0.0, count
    delay = CRASH_BACKOFF_S[min(count - 1, len(CRASH_BACKOFF_S) - 1)]
    _crash_next_start[name] = now + delay
    return True, delay, count


def _crash_gate_open(name: str) -> bool:
  with _crash_lock:
    if name in _crash_gave_up:
      return False
    return time.monotonic() >= _crash_next_start.get(name, 0.0)


def _note_gpu_healthy(name: str) -> None:
  """A daemon that keeps running long enough is considered recovered."""
  now = time.monotonic()
  since = _crash_alive_since.setdefault(name, now)
  if now - since >= CRASH_HEALTHY_S:
    _crash_state_reset(name)


def _save_gpu_coredump(name: str) -> None:
  """Persist the amdgpu devcoredump (sysfs read consumes it)."""
  try:
    from openpilot.common.hardware.hw import Paths
    out_dir = Path(Paths.swaglog_root())
  except Exception:
    return

  try:
    out_dir.mkdir(parents=True, exist_ok=True)
  except OSError:
    return

  deadline = time.monotonic() + 6.0
  while time.monotonic() < deadline:
    for src in glob.glob('/sys/class/drm/card*/device/devcoredump/data'):
      data = None
      try:
        with open(src, 'rb') as fin:
          data = fin.read()
      except PermissionError:
        try:
          res = subprocess.run(['sudo', '-n', 'cat', src], capture_output=True, timeout=20)
          data = res.stdout if res.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
          data = None
      except OSError:
        data = None

      if not data:
        continue

      dst = out_dir / f"gpu_coredump_{time.strftime('%Y%m%d_%H%M%S')}_{name}.bin"
      try:
        dst.write_bytes(data)
        cloudlog.error(f"saved GPU devcoredump to {dst} ({len(data)} bytes)")
      except OSError as e:
        cloudlog.error(f"failed to save GPU devcoredump {dst}: {e}")
    time.sleep(0.5)


def ensure_running(procs: ValuesView[ManagerProcess], started: bool, params: Params, CP: car.CarParams,
                   not_run: list[str] | None=None) -> list[ManagerProcess]:
  if not_run is None:
    not_run = []

  running = []
  for p in procs:
    # Reap crashed processes so they can be cleanly restarted below.
    if p.name in CRASH_LOOP_GATED_PROCS and p.proc is not None and p.proc.exitcode is not None and not p.shutting_down:
      exitcode = p.proc.exitcode
      cloudlog.error(f"Process {p.name} crashed with exitcode {exitcode}")
      p.stop(retry=False)
      _crash_alive_since.pop(p.name, None)
      threading.Thread(target=_save_gpu_coredump, args=(p.name,), daemon=True).start()
      may_restart, delay, count = _note_gpu_crash(p.name)
      if not may_restart:
        cloudlog.error(f"{p.name} crashed {count} times and the GPU is not recovering: not restarting it. "
                       "Toggle openpilot off/on (or restart openpilot) to retry; "
                       "see gpu_coredump_*.bin in the log folder")
      elif delay > 0:
        cloudlog.error(f"{p.name} crash #{count}: waiting {delay:.0f}s before restart")

    should_run = p.enabled and p.name not in not_run and p.should_run(started, params, CP)
    if p.name in CRASH_LOOP_GATED_PROCS:
      if should_run:
        should_run = _crash_gate_open(p.name)
      else:
        # the session was stopped on purpose (offroad): the next engage is an explicit retry
        _crash_state_reset(p.name)

    if should_run:
      running.append(p)
    else:
      p.stop(block=False)

  for p in running:
    if isinstance(p, PythonProcess) and not p.recover():
      continue
    p.start()

  for p in procs:
    if p.name in CRASH_LOOP_GATED_PROCS and p.proc is not None and p.proc.exitcode is None:
      _note_gpu_healthy(p.name)

  return running
