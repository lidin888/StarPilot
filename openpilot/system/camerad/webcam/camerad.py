#!/usr/bin/env python3
import threading
import os
import platform
import time
import queue
from collections import namedtuple

from openpilot.cereal.visionipc import VisionStreamType
from msgq.visionipc import VisionIpcServer
from openpilot.cereal import messaging

from openpilot.system.camerad.webcam.camera import CameraMJPG
from openpilot.common.realtime import Ratekeeper

NARROW_ROAD_CAM = os.getenv("NARROW_ROAD_CAM", os.getenv("ROAD_CAM", "0"))
WIDE_CAM = os.getenv("WIDE_CAM")
DRIVER_CAM = os.getenv("DRIVER_CAM")

CameraType = namedtuple("CameraType", ["msg_name", "stream_type", "cam_id"])
CAMERAS = [
  CameraType("narrowRoadCameraState", VisionStreamType.VISION_STREAM_NARROW_ROAD, NARROW_ROAD_CAM),
]
if WIDE_CAM:
  CAMERAS.append(CameraType("wideRoadCameraState", VisionStreamType.VISION_STREAM_WIDE_ROAD, WIDE_CAM))
if DRIVER_CAM:
  CAMERAS.append(CameraType("cabinCameraState", VisionStreamType.VISION_STREAM_CABIN, DRIVER_CAM))

class Camerad:
  def __init__(self):
    self.pm = messaging.PubMaster([c.msg_name for c in CAMERAS])
    self.vipc_server = VisionIpcServer("camerad")

    self.cameras = []
    for c in CAMERAS:
      cam_device = f"/dev/video{c.cam_id}" if platform.system() != "Darwin" else c.cam_id
      print(f"opening {c.msg_name} at {cam_device}")
      cam = CameraMJPG(c.msg_name, c.stream_type, cam_device)
      self.cameras.append(cam)
      self.vipc_server.create_buffers(c.stream_type, 20, cam.W, cam.H)

    self.vipc_server.start_listener()
    self.dual_cam = len(self.cameras) >= 2
    self._last_timestamp = 0  # ensure strictly monotonic timestamps
    self._reader_counts = [0] * len(self.cameras)  # actual capture counts

  def _next_timestamp(self):
    """Return a strictly monotonic nanosecond timestamp."""
    ts = int(time.monotonic() * 1e9)
    # Ensure strictly increasing
    if ts <= self._last_timestamp:
      ts = self._last_timestamp + 1
    self._last_timestamp = ts
    return ts

  def _send_yuv(self, yuv, frame_id, timestamp, pub_type, yuv_type):
    self.vipc_server.send(yuv_type, yuv, frame_id, timestamp, timestamp)
    dat = messaging.new_message(pub_type, valid=True)
    msg = {
      "frameId": frame_id,
      "transform": [1.0, 0.0, 0.0,
                    0.0, 1.0, 0.0,
                    0.0, 0.0, 1.0]
    }
    setattr(dat, pub_type, msg)
    self.pm.send(pub_type, dat)

  def _camera_reader(self, cam_index, frame_queue):
    """Read frames from camera and put into queue. Drops old frames if queue is full."""
    cam = self.cameras[cam_index]
    for yuv in cam.read_frames():
      self._reader_counts[cam_index] += 1
      # Drop old frame if queue is full to stay in sync
      try:
        frame_queue.get_nowait()
      except queue.Empty:
        pass
      frame_queue.put(yuv)

  def _dual_cam_sender(self):
    """Pull from both queues, pair frames, send with shared frame_id and timestamp."""
    queues = [queue.Queue(maxsize=2) for _ in self.cameras]
    # Start reader threads
    for i in range(len(self.cameras)):
      t = threading.Thread(target=self._camera_reader, args=(i, queues[i]), daemon=True)
      t.start()

    shared_frame_id = 0
    last_log_t = time.monotonic()
    last_counts = [0] * len(self.cameras)
    rk = Ratekeeper(20, None)
    while True:
      # Get one frame from each camera (blocks until available)
      frames = []
      for q in queues:
        try:
          frames.append(q.get(timeout=2.0))
        except queue.Empty:
          print("WARNING: timeout waiting for camera frame")
          frames = None
          break

      if frames is not None:
        timestamp = self._next_timestamp()
        for i, cam in enumerate(self.cameras):
          self._send_yuv(frames[i], shared_frame_id, timestamp, cam.cam_type_state, cam.stream_type)
        shared_frame_id += 1

      # Print real capture FPS every second
      now = time.monotonic()
      dt = now - last_log_t
      if dt >= 1.0:
        for i, cam in enumerate(self.cameras):
          fps = (self._reader_counts[i] - last_counts[i]) / dt
          print(f"[camerad] {cam.cam_type_state}: {fps:.1f}", flush=True)
        last_log_t = now
        last_counts = self._reader_counts[:]

      rk.keep_time()

  def _single_cam_runner(self, cam):
    """Single camera mode: simple sequential send."""
    last_log_t = time.monotonic()
    last_frame_id = 0
    rk = Ratekeeper(20, None)
    for yuv in cam.read_frames():
      ts = self._next_timestamp()
      self._send_yuv(yuv, cam.cur_frame_id, ts, cam.cam_type_state, cam.stream_type)
      cam.cur_frame_id += 1

      # Print FPS every second
      now = time.monotonic()
      if now - last_log_t >= 1.0:
        fps = (cam.cur_frame_id - last_frame_id) / (now - last_log_t)
        print(f"[camerad] FPS: {fps:.1f}", flush=True)
        last_log_t = now
        last_frame_id = cam.cur_frame_id

      rk.keep_time()

  def run(self):
    if self.dual_cam:
      self._dual_cam_sender()
    else:
      self._single_cam_runner(self.cameras[0])


def main():
  camerad = Camerad()
  camerad.run()


if __name__ == "__main__":
  main()
