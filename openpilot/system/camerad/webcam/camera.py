import ctypes
import threading
import queue
import os
import time
import cv2
import numpy as np

# ============================================================
# libyuv: MJPG → NV12 一步直解（与 C++ camerad 相同路径）
# 使用项目自带的 libyuv（版本 1922，MJPG 解码可靠）
# ============================================================
_LIBYUV_PATH = os.path.join(
  os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
  "third_party", "libyuv", "libyuv", "libyuv.so"
)
try:
  _libyuv = ctypes.CDLL(_LIBYUV_PATH)
  _libyuv.MJPGToNV12.restype = ctypes.c_int
  _libyuv.MJPGToNV12.argtypes = [
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,   # sample, sample_size
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,      # dst_y, dst_stride_y
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,      # dst_uv, dst_stride_uv
    ctypes.c_int, ctypes.c_int,                        # src_width, src_height
    ctypes.c_int, ctypes.c_int,                        # dst_width, dst_height
  ]
  _libyuv.I420ToNV12.restype = ctypes.c_int
  _libyuv.I420ToNV12.argtypes = [
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,      # src_y, src_stride_y
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,      # src_u, src_stride_u
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,      # src_v, src_stride_v
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,      # dst_y, dst_stride_y
    ctypes.POINTER(ctypes.c_uint8), ctypes.c_int,      # dst_uv, dst_stride_uv
    ctypes.c_int, ctypes.c_int,                        # width, height
  ]
  _HAS_LIBYUV = True
  print(f"[CameraMJPG] libyuv loaded: {_LIBYUV_PATH}")
except (OSError, AttributeError) as e:
  _HAS_LIBYUV = False
  print(f"[CameraMJPG] libyuv not available ({e}), using cv2 BGR fallback")


def _mjpg_to_nv12(mjpg_bytes, nv12_buf, W, H):
  """Decode MJPG bytes directly to NV12 using libyuv (same as C++ camerad).

  Writes directly into pre-allocated nv12_buf numpy array — zero extra copy.
  Returns nv12_buf (numpy array with buffer protocol, no tobytes needed).
  """
  sample = (ctypes.c_uint8 * len(mjpg_bytes)).from_buffer_copy(mjpg_bytes)
  y_plane = nv12_buf[:W * H]
  uv_plane = nv12_buf[W * H:]

  ret = _libyuv.MJPGToNV12(
    sample, len(mjpg_bytes),
    y_plane.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), W,
    uv_plane.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), W,
    W, H, W, H)

  return nv12_buf if ret == 0 else None


def _bgr_to_nv12(bgr, nv12_buf):
  """BGR → NV12. Uses libyuv I420ToNV12 for SIMD UV interleave if available,
  otherwise falls back to numpy slice assignment.
  Y plane output is identical in both paths; UV differs slightly (libyuv uses filtered downsampling).
  """
  H, W = bgr.shape[:2]
  i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)

  if _HAS_LIBYUV:
    y_plane = i420[:H, :W]
    u_plane = i420[H:H + H // 2, :W // 2]
    v_plane = i420[H + H // 2:, :W // 2]
    ret = _libyuv.I420ToNV12(
      y_plane.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), W,
      u_plane.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), W // 2,
      v_plane.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), W // 2,
      nv12_buf[:W * H].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), W,
      nv12_buf[W * H:].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), W,
      W, H)
    if ret == 0:
      return nv12_buf
    # libyuv failed, fall through to numpy

  # Pure numpy fallback (no libyuv)
  flat = i420.ravel()
  y_size = H * W
  uv_size = y_size // 4
  nv12_buf[:y_size] = flat[:y_size]
  nv12_buf[y_size::2] = flat[y_size:y_size + uv_size]
  nv12_buf[y_size + 1::2] = flat[y_size + uv_size:]
  return nv12_buf


class Camera:
  def __init__(self, cam_type_state, stream_type, camera_id):
    try:
      camera_id = int(camera_id)
    except ValueError:  # allow strings, ex: /dev/video0
      pass
    self.cam_type_state = cam_type_state
    self.stream_type = stream_type
    self.cur_frame_id = 0

    import av
    self.container = av.open(camera_id)
    assert self.container.streams.video, f"Can't open video stream for camera {camera_id}"
    self.video_stream = self.container.streams.video[0]
    self.W = self.video_stream.codec_context.width
    self.H = self.video_stream.codec_context.height
    self._nv12_buf = np.empty(self.W * self.H * 3 // 2, dtype=np.uint8)

  def read_frames(self):
    import av
    for frame in self.container.decode(self.video_stream):
      img = frame.to_ndarray(format='bgr24')
      _bgr_to_nv12(img, self._nv12_buf)
      yield self._nv12_buf
    self.container.close()


class CameraMJPG:
  def __init__(self, cam_type_state, stream_type, camera_id, max_queue_size=6):
    try:
      camera_id = int(camera_id)
    except ValueError:
      pass

    self._camera_id = camera_id
    self.cap = cv2.VideoCapture(camera_id)
    if not self.cap.isOpened():
      raise OSError(f"无法打开摄像头设备 {camera_id}")

    self._configure_camera_format("MJPG")
    actual_format = self._get_current_format()
    print(f"[CameraMJPG] 数据格式: {actual_format}")

    # Try raw MJPG mode: skip cv2 internal BGR decode, use libyuv instead
    self._use_raw_mjpg = False
    if _HAS_LIBYUV:
      self.cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
      if self.cap.get(cv2.CAP_PROP_CONVERT_RGB) == 0:
        self._use_raw_mjpg = True
        print("[CameraMJPG] 原始MJPG模式: 开启 (libyuv MJPGToNV12 直解)")
      else:
        print("[CameraMJPG] 原始MJPG模式: 不可用, 使用cv2 BGR回退")
    else:
      print("[CameraMJPG] libyuv不可用, 使用cv2 BGR回退")

    self.fps = self.cap.get(cv2.CAP_PROP_FPS)
    print(f"[CameraMJPG] FPS: {self.fps}")

    # Print final conversion path summary
    if self._use_raw_mjpg:
      mode = "MJPG → libyuv MJPGToNV12 (直解, 最快)"
    elif _HAS_LIBYUV:
      mode = "MJPG → cv2 BGR → I420 → libyuv I420ToNV12 (SIMD UV交织)"
    else:
      mode = "MJPG → cv2 BGR → I420 → numpy UV交织 (纯Python回退)"
    print(f"[CameraMJPG] 转换路径: {mode}")

    self.W = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    self.H = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    self.cur_frame_id = 0
    self.cam_type_state = cam_type_state
    self.stream_type = stream_type
    self.current_format = actual_format

    # Pipeline: capture thread → convert thread → output
    self.frame_queue = queue.Queue(maxsize=2)
    self.output_queue = queue.Queue(maxsize=max_queue_size)
    self.stop_event = threading.Event()

    # Pre-allocate NV12 buffer — reused every frame, no per-frame allocation
    self._nv12_buf = np.empty(self.W * self.H * 3 // 2, dtype=np.uint8)

    # 1 capture thread + 1 convert thread
    self.read_thread = threading.Thread(target=self._frame_reader, daemon=True)
    self.convert_thread = threading.Thread(target=self._frame_converter, daemon=True)
    self.read_thread.start()
    self.convert_thread.start()

  def _configure_camera_format(self, target_fourcc):
    fourcc = cv2.VideoWriter_fourcc(*target_fourcc)
    self.cap.set(cv2.CAP_PROP_FOURCC, fourcc)
    self.cap.set(cv2.CAP_PROP_FOURCC, fourcc)
    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    self.cap.set(cv2.CAP_PROP_FPS, 20)

  def _get_current_format(self):
    fourcc_code = int(self.cap.get(cv2.CAP_PROP_FOURCC))
    return ''.join([chr((fourcc_code >> 8 * i) & 0xFF) for i in range(4)])

  def _frame_reader(self):
    """Read frames from camera, drop old if queue full to stay real-time.
    Auto-reinitializes on consecutive failures (same as C++ camerad).
    """
    consecutive_failures = 0
    MAX_CONSECUTIVE_FAILURES = 10  # same as C++

    while not self.stop_event.is_set():
      ret, frame = self.cap.read()
      if not ret:
        consecutive_failures += 1
        if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
          print(f"[CameraMJPG] {consecutive_failures} consecutive read failures, reinitializing...")
          self.cap.release()
          time.sleep(0.1)
          self.cap = cv2.VideoCapture(self._camera_id)
          if self.cap.isOpened():
            self._configure_camera_format("MJPG")
            if self._use_raw_mjpg:
              self.cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
            consecutive_failures = 0
            print(f"[CameraMJPG] Reinitialized successfully")
          else:
            print(f"[CameraMJPG] Reinitialization failed, retrying in 0.5s...")
            time.sleep(0.5)
        continue

      consecutive_failures = 0
      # Drop previous frame if not yet consumed — prefer latest frame
      try:
        self.frame_queue.get_nowait()
      except queue.Empty:
        pass
      try:
        self.frame_queue.put(frame, timeout=0.1)
      except queue.Full:
        continue

  def _frame_converter(self):
    """Convert frames to NV12. Output is numpy array (buffer protocol, no tobytes)."""
    while not self.stop_event.is_set() or not self.frame_queue.empty():
      try:
        frame = self.frame_queue.get(timeout=0.1)
      except queue.Empty:
        continue

      if self._use_raw_mjpg:
        # frame is raw MJPG bytes (shape: (1, N) or (N,))
        mjpg_bytes = frame.ravel().tobytes()
        result = _mjpg_to_nv12(mjpg_bytes, self._nv12_buf, self.W, self.H)
        if result is not None:
          self._put_output(result)
          continue
        # libyuv decode failed — skip frame (can't treat 1-channel MJPG as BGR)
        if not hasattr(self, '_mjpg_fail_count'):
          self._mjpg_fail_count = 0
        self._mjpg_fail_count += 1
        if self._mjpg_fail_count <= 5 or self._mjpg_fail_count % 100 == 0:
          print(f"[CameraMJPG] MJPGToNV12 failed (#{self._mjpg_fail_count}, "
                f"size={len(mjpg_bytes)}, shape={frame.shape}, "
                f"W={self.W}, H={self.H})")
        continue

      # BGR path (frame is HxWx3 BGR image from cv2 internal decode)
      _bgr_to_nv12(frame, self._nv12_buf)
      self._put_output(self._nv12_buf)

  def _put_output(self, nv12_array):
    """Put NV12 data to output queue, drop oldest if full.
    Must copy the pre-allocated buffer since it's reused next frame.
    VIPC send() accepts buffer protocol, so numpy array works directly.
    """
    frame_copy = nv12_array.copy()
    try:
      self.output_queue.put(frame_copy, timeout=0.1)
    except queue.Full:
      try:
        self.output_queue.get_nowait()
        self.output_queue.put(frame_copy)
      except queue.Empty:
        pass

  def read_frames(self):
    try:
      while not self.stop_event.is_set() or not self.output_queue.empty():
        try:
          nv12_array = self.output_queue.get(timeout=0.5)
          yield nv12_array
        except queue.Empty:
          if self.stop_event.is_set():
            break
    finally:
      self.stop_event.set()
      self.read_thread.join()
      self.convert_thread.join()
      self.cap.release()

  def __del__(self):
    if hasattr(self, 'stop_event'):
      self.stop_event.set()
    if hasattr(self, 'cap') and self.cap.isOpened():
      self.cap.release()
