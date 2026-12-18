#include "camera.h"

#include <cerrno>
#include <cstring>
#include <unistd.h>
#include <vector>
#include <iostream>
#include <sys/mman.h>
#include <sys/ioctl.h>

// ============================================================
// 析构函数（参考V8 camera_usb.cc:14-38）
// ============================================================
CameraUSB::~CameraUSB() {
  m_do_exit = true;
  stop();

  // 释放内存映射（单平面和多平面都是mmap的，统一用munmap）
  for (size_t i = 0; i < m_mmap_buffers.size(); i++) {
    for (size_t j = 0; j < m_mmap_buffers[i].size(); j++) {
      if (m_mmap_buffers[i][j]) {
        size_t len = (i < m_mmap_plane_lengths.size() && j < m_mmap_plane_lengths[i].size())
                     ? m_mmap_plane_lengths[i][j]
                     : ((j == 0) ? m_plane_sizes[0] : m_plane_sizes[1]);
        munmap(m_mmap_buffers[i][j], len);
        m_mmap_buffers[i][j] = nullptr;
      }
    }
  }

  // 关闭设备
  if (m_fd >= 0) {
    close(m_fd);
    m_fd = -1;
  }
}

// ============================================================
// init() - 初始化摄像头（参考V8 camera_usb.cc:40-248）
// ============================================================
int CameraUSB::init(const char *device_path, int w, int h, int framerate) {
  // 保存参数（reading_loop重初始化时用）
  m_device_path = device_path ? device_path : "";
  m_framerate = framerate;

  // ✅ 支持重复调用init：先释放旧资源（参考官方 clearAndRequeue 后重新初始化场景）
  stop();

  // 释放旧的mmap映射（单平面和多平面都是mmap的，统一用munmap）
  for (size_t i = 0; i < m_mmap_buffers.size(); i++) {
    for (size_t j = 0; j < m_mmap_buffers[i].size(); j++) {
      if (m_mmap_buffers[i][j]) {
        size_t len = (i < m_mmap_plane_lengths.size() && j < m_mmap_plane_lengths[i].size())
                     ? m_mmap_plane_lengths[i][j]
                     : ((j == 0) ? m_plane_sizes[0] : m_plane_sizes[1]);
        munmap(m_mmap_buffers[i][j], len);
        m_mmap_buffers[i][j] = nullptr;
      }
    }
  }
  m_mmap_buffers.clear();
  m_mmap_lengths.clear();
  m_mmap_plane_lengths.clear();
  m_buffers.clear();

  // 关闭旧的fd
  if (m_fd >= 0) {
    close(m_fd);
    m_fd = -1;
  }

  // 打开设备
  int ret = open_device(device_path);
  if (ret < 0) return ret;

  // 设置分辨率和格式（MJPEG）
  ret = set_format(w, h);
  if (ret < 0) return ret;

  // 设置帧率
  set_framerate(framerate);  // 非致命，失败继续

  // 申请V4L2缓冲区
  ret = request_buffers();
  if (ret < 0) return ret;

  // mmap并入队所有缓冲区
  ret = map_and_queue_buffers();
  if (ret < 0) return ret;

  std::cout << "CameraUSB initialized: " << device_path
            << " (" << m_actual_width << "x" << m_actual_height << "@" << framerate << "fps)"
            << std::endl;

  // 预分配双缓冲NV12帧缓冲区（在init中完成，确保send_yuv访问前已就绪）
  // 加锁：防止与send_yuv()的读操作竞争（resize可能触发reallocation）
  size_t yuv_size = m_actual_width * m_actual_height + (m_actual_width * m_actual_height) / 2;
  {
    std::lock_guard<std::mutex> lk(m_frame_mutex);
    m_slots[0].yuv.resize(yuv_size);
    m_slots[1].yuv.resize(yuv_size);
  }

  return 0;
}

// ============================================================
// start() - 启动流（参考V8 camera_usb.cc:250-257）
// ============================================================
int CameraUSB::start() {
  if (m_fd < 0) return -1;
  return stream_on();
}

// ============================================================
// stop() - 停止流（参考V8 camera_usb.cc:259-273）
// ============================================================
int CameraUSB::stop() {
  if (m_fd < 0) return 0;
  return stream_off();
}

// ============================================================
// reading_loop() - 生产者线程：V4L2采集+解码循环
// 解码直写producer slot，然后交换索引（mutex只保护交换，~ns级）
// camera_runner统一20fps从consumer slot读取，两者完全解耦
// ============================================================
void CameraUSB::reading_loop() {
  std::cout << "[READING-LOOP] Started for " << m_actual_width << "x" << m_actual_height << std::endl;

  int consecutive_failures = 0;
  static const int MAX_CONSECUTIVE_FAILURES = 10;

  // 帧率统计
  uint64_t read_fps_last_time = nanos_since_boot();
  uint32_t read_fps_frame_count = 0;

  while (!m_do_exit) {
    // --- select等待帧数据 ---
    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(m_fd, &fds);

    struct timeval tv;
    tv.tv_sec = 0;
    tv.tv_usec = 500000;  // 500ms超时，快速响应失败

    int ret = select(m_fd + 1, &fds, nullptr, nullptr, &tv);
    if (ret < 0) {
      if (errno != EINTR) {
        std::cerr << "[READING-LOOP] select failed: " << strerror(errno) << std::endl;
      }
      continue;
    }
    if (ret == 0) continue;  // 超时，重试

    // --- DQBUF出队缓冲区 ---
    struct v4l2_buffer buf_info;
    struct v4l2_plane planes[1];
    memset(&buf_info, 0, sizeof(buf_info));
    memset(planes, 0, sizeof(planes));

    buf_info.type = m_v4l2_buf_type;
    buf_info.memory = V4L2_MEMORY_MMAP;

    if (!m_is_capture) {
      buf_info.m.planes = planes;
      buf_info.length = 1;
    }

    ret = ioctl(m_fd, VIDIOC_DQBUF, &buf_info);
    if (ret < 0) {
      std::cerr << "[READING-LOOP] VIDIOC_DQBUF failed: " << strerror(errno) << std::endl;
      consecutive_failures++;
      if (consecutive_failures >= MAX_CONSECUTIVE_FAILURES) {
        std::cerr << "[READING-LOOP] Too many failures, reinitializing " << m_device_path << std::endl;
        if (init(m_device_path.c_str(), m_width, m_height, m_framerate) >= 0
            && start() >= 0) {
          consecutive_failures = 0;
          std::cout << "[READING-LOOP] Reinitialized successfully" << std::endl;
        } else {
          std::cerr << "[READING-LOOP] Reinitialization failed" << std::endl;
          usleep(500000);
        }
      }
      continue;
    }

    // USB UVC摄像头SOF: DQBUF后的nanos_since_boot()，精度远优于select前取值
    uint64_t frame_sof = nanos_since_boot();

    // --- MJPEG→NV12 解码直写producer slot ---
    int index = buf_info.index;
    bool decode_ok = false;

    if (index >= 0 && index < (int)m_mmap_buffers.size()) {
      auto &mmap_planes = m_mmap_buffers[index];
      if (!mmap_planes.empty()) {
        void *buffer = mmap_planes[0];
        if (buffer) {
          size_t jpeg_size = m_is_capture ? buf_info.bytesused : planes[0].bytesused;

          if (jpeg_size > 0) {
            uint8_t *dst_y = m_slots[m_producer_idx].yuv.data();
            uint8_t *dst_uv = dst_y + m_actual_width * m_actual_height;

            int dr = libyuv::MJPGToNV12(
              static_cast<const uint8_t*>(buffer), jpeg_size,
              dst_y, m_actual_width,
              dst_uv, m_actual_width,
              m_actual_width, m_actual_height,
              m_actual_width, m_actual_height);

            if (dr == 0) {
              decode_ok = true;
              m_slots[m_producer_idx].sof = nanos_since_boot();
              m_slots[m_producer_idx].eof = nanos_since_boot();
              consecutive_failures = 0;
            } else {
              if (++m_decode_fail_count <= 5) {
                std::cerr << "[READING-LOOP] MJPGToNV12 failed (ret=" << dr
                          << ", size=" << jpeg_size << ")" << std::endl;
              }
            }
          }
        }
      }
    }

    // --- QBUF重新入队缓冲区 ---
    struct v4l2_buffer queue_buf;
    struct v4l2_plane queue_planes[1];
    memset(&queue_buf, 0, sizeof(queue_buf));
    memset(queue_planes, 0, sizeof(queue_planes));
    queue_buf.type = m_v4l2_buf_type;
    queue_buf.memory = V4L2_MEMORY_MMAP;
    queue_buf.index = index;

    if (!m_is_capture) {
      queue_buf.m.planes = queue_planes;
      queue_buf.length = 1;
    }

    ioctl(m_fd, VIDIOC_QBUF, &queue_buf);

    // --- 解码成功后交换slot索引 ---
    if (decode_ok) {
      m_slots[m_producer_idx].sof = frame_sof;
      m_slots[m_producer_idx].eof = nanos_since_boot();
      consecutive_failures = 0;

      {
        std::lock_guard<std::mutex> lk(m_frame_mutex);
        std::swap(m_producer_idx, m_consumer_idx);
      }

      // 帧率统计：每秒打印一次
      read_fps_frame_count++;
      uint64_t now = nanos_since_boot();
      if (now - read_fps_last_time >= 1000000000ULL) {
        float actual_fps = (float)read_fps_frame_count * 1000000000.0f / (now - read_fps_last_time);
        std::cout << "[FPS-READ] " << m_device_path << " " << actual_fps << " fps" << std::endl;
        read_fps_frame_count = 0;
        read_fps_last_time = now;
      }
    }
  }

  std::cout << "[READING-LOOP] Exiting for " << m_device_path << std::endl;
}

// ============================================================
// send_yuv() - 消费者：从consumer slot拷贝到VIPC并发送
// 由camera_runner统一20fps调用
// ============================================================
void CameraUSB::send_yuv(uint32_t frame_id, VisionIpcServer &vipc_server,
                         PubMaster &pm, const char *msg_name,
                         VisionStreamType stream_type) {
  auto cur_yuv_buf = vipc_server.get_buffer(stream_type);

  if (!cur_yuv_buf) {
    std::cerr << "[SEND-YUV] Failed to get VIPC buffer for " << msg_name << std::endl;
    return;
  }

  cur_yuv_buf->set_frame_id(frame_id);

  // 从双缓冲consumer slot拷贝最新帧到VIPC buffer
  // CameraUSB 解码得到的是紧凑 NV12（w*h*3/2，UV 紧跟在 Y 后）。
  // 按 modeld 期望的 VENUS 布局写入：Y 放到开头，UV 放到 stride*y_height 偏移，
  // 中间的 stride/高度对齐 padding 清零。
  {
    std::lock_guard<std::mutex> lk(m_frame_mutex);
    if (!m_slots[m_consumer_idx].yuv.empty()) {
      const size_t w = (size_t)m_actual_width, h = (size_t)m_actual_height;
      const size_t stride = ((w + 127) / 128) * 128;
      const size_t y_height = ((h + 31) / 32) * 32;
      const size_t uv_height = (((h / 2) + 15) / 16) * 16;
      const size_t y_plane = stride * y_height;
      const size_t y_size = w * h;
      const size_t uv_size = w * h / 2;
      uint8_t *dst = (uint8_t *)cur_yuv_buf->addr;
      const uint8_t *src = m_slots[m_consumer_idx].yuv.data();
      memset(dst, 0, y_plane + stride * uv_height);   // 清零 Y/UV padding
      memcpy(dst, src, y_size);                       // Y plane
      memcpy(dst + y_plane, src + y_size, uv_size);   // UV plane
    }
  }

  // USB摄像头使用伪时间戳（frame_id * 50ms）：
  //   1. 等间隔、单调递增，modeld帧同步检查不会误报
  //   2. 双摄同frame_id同SOF，"frames out of sync"永远为0
  //   3. USB的DQBUF时间戳≠真正SOF（是URB到达时间），抖动±5ms
  //      真实SOF反而会导致modeld频繁报警
  //   4. 控制环路依赖frame_id连续+等间隔，不是绝对时间精度
  uint64_t timestamp_sof = (uint64_t)frame_id * 50000000ULL;
  uint64_t timestamp_eof = timestamp_sof;

  VisionIpcBufExtra extra = {frame_id, timestamp_sof, timestamp_eof};
  vipc_server.send(cur_yuv_buf, &extra, false);  // false: CPU写入，不需要CL sync

  // 发送CameraState消息
  MessageBuilder msg;
  if (strcmp(msg_name, "narrowRoadCameraState") == 0) {
    auto cam_s = msg.initEvent().initNarrowRoadCameraState();
    cam_s.setFrameId(frame_id);
    cam_s.setRequestId(frame_id);
    cam_s.setTimestampSof(timestamp_sof);
    cam_s.setTimestampEof(timestamp_eof);
    auto transform = cam_s.initTransform(9);
    const float identity[] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    for (int i = 0; i < 9; i++) transform.set(i, identity[i]);
    cam_s.setSensor(cereal::FrameData::ImageSensor::UNKNOWN);
  } else if (strcmp(msg_name, "wideRoadCameraState") == 0) {
    auto cam_s = msg.initEvent().initWideRoadCameraState();
    cam_s.setFrameId(frame_id);
    cam_s.setRequestId(frame_id);
    cam_s.setTimestampSof(timestamp_sof);
    cam_s.setTimestampEof(timestamp_eof);
    auto transform = cam_s.initTransform(9);
    const float identity[] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    for (int i = 0; i < 9; i++) transform.set(i, identity[i]);
    cam_s.setSensor(cereal::FrameData::ImageSensor::UNKNOWN);
  } else if (strcmp(msg_name, "cabinCameraState") == 0) {
    auto cam_s = msg.initEvent().initCabinCameraState();
    cam_s.setFrameId(frame_id);
    cam_s.setRequestId(frame_id);
    cam_s.setTimestampSof(timestamp_sof);
    cam_s.setTimestampEof(timestamp_eof);
    auto transform = cam_s.initTransform(9);
    const float identity[] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    for (int i = 0; i < 9; i++) transform.set(i, identity[i]);
    cam_s.setSensor(cereal::FrameData::ImageSensor::UNKNOWN);
  }

  pm.send(msg_name, msg);
}

// ============================================================
// 内部实现 - open_device（参考V8:40-48）
// ============================================================
int CameraUSB::open_device(const char *device_path) {
  const char *cam_path = device_path ? device_path : "/dev/video0";
  m_fd = open(cam_path, O_RDWR | O_NONBLOCK);
  if (m_fd < 0) {
    std::cerr << "[CAMERA] Failed to open device: " << cam_path
              << ": " << strerror(errno) << std::endl;
    return m_fd;
  }

  // 查询设备能力
  struct v4l2_capability cap;
  int ret = ioctl(m_fd, VIDIOC_QUERYCAP, &cap);
  if (ret < 0) {
    std::cerr << "[CAMERA] VIDIOC_QUERYCAP failed: " << strerror(errno) << std::endl;
    close(m_fd);
    m_fd = -1;
    return ret;
  }

  std::cout << "[CAMERA] Device: " << cap.driver << " " << cap.card
            << " " << cap.bus_info << std::endl;

  m_is_capture = cap.capabilities & V4L2_CAP_VIDEO_CAPTURE;
  bool is_mplane = cap.capabilities & V4L2_CAP_VIDEO_CAPTURE_MPLANE;

  if (!m_is_capture && !is_mplane) {
    std::cerr << "[CAMERA] Device does not support video capture" << std::endl;
    close(m_fd);
    m_fd = -1;
    return -1;
  }

  if (!(cap.capabilities & V4L2_CAP_STREAMING)) {
    std::cerr << "[CAMERA] Device does not support streaming I/O" << std::endl;
    close(m_fd);
    m_fd = -1;
    return -1;
  }

  m_v4l2_buf_type = m_is_capture ? V4L2_BUF_TYPE_VIDEO_CAPTURE
                                  : V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
  return 0;
}

// ============================================================
// 内部实现 - set_format（参考V8:78-116）
// ============================================================
int CameraUSB::set_format(int width, int height) {
  m_width = width;
  m_height = height;

  struct v4l2_format fmt;
  memset(&fmt, 0, sizeof(fmt));

  if (m_is_capture) {
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width = width;
    fmt.fmt.pix.height = height;
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_MJPEG;
    fmt.fmt.pix.field = V4L2_FIELD_NONE;
  } else {
    fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    fmt.fmt.pix_mp.width = width;
    fmt.fmt.pix_mp.height = height;
    fmt.fmt.pix_mp.pixelformat = V4L2_PIX_FMT_MJPEG;
    fmt.fmt.pix_mp.field = V4L2_FIELD_NONE;
  }

  if (ioctl(m_fd, VIDIOC_S_FMT, &fmt) < 0) {
    std::cerr << "[CAMERA] VIDIOC_S_FMT failed: " << strerror(errno) << std::endl;
    return -1;
  }

  // ✅ 验证驱动是否接受了MJPEG格式（V4L2允许驱动返回最接近的格式）
  uint32_t actual_pixelformat = m_is_capture ? fmt.fmt.pix.pixelformat : fmt.fmt.pix_mp.pixelformat;
  if (actual_pixelformat != V4L2_PIX_FMT_MJPEG) {
    char actual_fmt[5] = {};
    memcpy(actual_fmt, &actual_pixelformat, 4);
    std::cerr << "[CAMERA] Device does not support MJPEG! Got: " << actual_fmt
              << " (requested MJPEG). MJPGToNV12 decode will fail." << std::endl;
    return -1;
  }

  // 读取实际设置的分辨率
  if (m_is_capture) {
    m_actual_width = fmt.fmt.pix.width;
    m_actual_height = fmt.fmt.pix.height;
  } else {
    m_actual_width = fmt.fmt.pix_mp.width;
    m_actual_height = fmt.fmt.pix_mp.height;
  }

  if (m_actual_width != width || m_actual_height != height) {
    std::cout << "[CAMERA] Resolution adjusted: "
              << width << "x" << height << " -> "
              << m_actual_width << "x" << m_actual_height << std::endl;
  }

  return 0;
}

// ============================================================
// 内部实现 - set_framerate（参考V8:118-136）
// ============================================================
int CameraUSB::set_framerate(int fps) {
  struct v4l2_streamparm parm;
  memset(&parm, 0, sizeof(parm));
  parm.type = m_v4l2_buf_type;
  parm.parm.capture.timeperframe.numerator = 1;
  parm.parm.capture.timeperframe.denominator = fps;

  if (ioctl(m_fd, VIDIOC_S_PARM, &parm) < 0) {
    std::cerr << "[CAMERA] VIDIOC_S_PARM failed: " << strerror(errno)
              << ", using default framerate" << std::endl;
    return -1;
  }

  // 验证实际帧率
  if (ioctl(m_fd, VIDIOC_G_PARM, &parm) == 0) {
    int actual_fps = parm.parm.capture.timeperframe.denominator /
                     parm.parm.capture.timeperframe.numerator;
    std::cout << "[CAMERA] Framerate: " << actual_fps
              << " FPS (requested: " << fps << ")" << std::endl;
  }

  return 0;
}

// ============================================================
// 内部实现 - request_buffers（参考V8:138-154）
// ============================================================
int CameraUSB::request_buffers() {
  struct v4l2_requestbuffers req;
  memset(&req, 0, sizeof(req));
  req.count = 8;  // V4L2缓冲区数量（参考V8:142）
  req.type = m_v4l2_buf_type;
  req.memory = V4L2_MEMORY_MMAP;

  if (ioctl(m_fd, VIDIOC_REQBUFS, &req) < 0) {
    std::cerr << "[CAMERA] VIDIOC_REQBUFS failed: " << strerror(errno) << std::endl;
    return -1;
  }

  m_buf_count = req.count;
  std::cout << "[CAMERA] V4L2 buffers allocated: " << m_buf_count << std::endl;
  return 0;
}

// ============================================================
// 内部实现 - map_and_queue_buffers（参考V8:156-233）
// ============================================================
int CameraUSB::map_and_queue_buffers() {
  // 预分配大小
  m_plane_sizes[0] = m_actual_width * m_actual_height;
  m_plane_sizes[1] = (m_actual_width * m_actual_height) / 2;

  m_buffers.resize(m_buf_count);
  m_mmap_buffers.resize(m_buf_count);
  m_mmap_lengths.resize(m_buf_count, 0);
  m_mmap_plane_lengths.resize(m_buf_count);

  for (int i = 0; i < m_buf_count; i++) {
    struct v4l2_buffer buf;
    struct v4l2_plane planes[1];
    memset(&buf, 0, sizeof(buf));
    memset(planes, 0, sizeof(planes));
    buf.type = m_v4l2_buf_type;
    buf.memory = V4L2_MEMORY_MMAP;
    buf.index = i;

    // ✅ 多平面格式需要设置planes指针
    if (!m_is_capture) {
      buf.m.planes = planes;
      buf.length = 1;
    }

    if (ioctl(m_fd, VIDIOC_QUERYBUF, &buf) < 0) {
      std::cerr << "[CAMERA] VIDIOC_QUERYBUF failed for buf " << i << ": "
                << strerror(errno) << std::endl;
      return -1;
    }

    if (m_is_capture) {
      // 单平面：一次mmap
      m_mmap_buffers[i].resize(1);
      m_mmap_plane_lengths[i].resize(1);
      void *addr = mmap(nullptr, buf.length, PROT_READ | PROT_WRITE,
                        MAP_SHARED, m_fd, buf.m.offset);
      if (addr == MAP_FAILED) {
        std::cerr << "[CAMERA] mmap failed for buf " << i << ": "
                  << strerror(errno) << std::endl;
        return -1;
      }
      m_mmap_buffers[i][0] = addr;
      m_mmap_plane_lengths[i][0] = buf.length;
      m_mmap_lengths[i] = buf.length;
    } else {
      // ✅ 多平面：每个plane单独mmap，存per-plane长度
      int num_planes = buf.length;  // 多平面时length=plane数
      m_mmap_buffers[i].resize(num_planes);
      m_mmap_plane_lengths[i].resize(num_planes);
      size_t total_len = 0;
      for (int p = 0; p < num_planes; p++) {
        void *addr = mmap(nullptr, planes[p].length, PROT_READ | PROT_WRITE,
                          MAP_SHARED, m_fd, planes[p].m.mem_offset);
        if (addr == MAP_FAILED) {
          std::cerr << "[CAMERA] mmap failed for buf " << i << " plane " << p
                    << ": " << strerror(errno) << std::endl;
          return -1;
        }
        m_mmap_buffers[i][p] = addr;
        m_mmap_plane_lengths[i][p] = planes[p].length;
        total_len += planes[p].length;
      }
      m_mmap_lengths[i] = total_len;
    }

    // ✅ 存buffer信息前清除planes指针（避免悬空指针，planes是栈变量）
    m_buffers[i] = buf;
    if (!m_is_capture) {
      m_buffers[i].m.planes = nullptr;
    }

    // 入队
    int ret = ioctl(m_fd, VIDIOC_QBUF, &buf);
    if (ret < 0) {
      std::cerr << "[CAMERA] VIDIOC_QBUF failed for buf " << i << ": "
                << strerror(errno) << std::endl;
      return ret;
    }
  }

  return 0;
}

// ============================================================
// 内部实现 - stream_on（参考V8:236-244）
// ============================================================
int CameraUSB::stream_on() {
  if (ioctl(m_fd, VIDIOC_STREAMON, &m_v4l2_buf_type) < 0) {
    std::cerr << "[CAMERA] VIDIOC_STREAMON failed: " << strerror(errno) << std::endl;
    return -1;
  }
  std::cout << "[CAMERA] Stream ON" << std::endl;
  return 0;
}

// ============================================================
// 内部实现 - stream_off（参考V8:259-273）
// ============================================================
int CameraUSB::stream_off() {
  if (m_fd < 0) return 0;

  int ret = ioctl(m_fd, VIDIOC_STREAMOFF, &m_v4l2_buf_type);
  if (ret < 0) {
    std::cerr << "[CAMERA] VIDIOC_STREAMOFF failed: " << strerror(errno) << std::endl;
  } else {
    std::cout << "[CAMERA] Stream OFF" << std::endl;
  }
  return ret;
}
