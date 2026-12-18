#ifndef CAMERA_HHH_
#define CAMERA_HHH_

#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>
#include <memory>
#include <mutex>
#include <atomic>

#include "common/util.h"
#include "common/timing.h"
#include "msgq/visionipc/visionipc_server.h"
#include "cereal/messaging/messaging.h"
#include "openpilot/cereal/visionstream.h"

// libyuv解码
extern "C" {
#include "libyuv/convert.h"
}

// ============================================================
// CameraUSB - USB摄像头驱动类
// 架构：生产者-消费者解耦
//   reading_loop(): 独立线程，V4L2采集+解码 → m_yuv_data
//   send_yuv():     由camerad统一调用，m_yuv_data → VIPC buffer → 发送
// ============================================================
class CameraUSB {
private:
  int m_fd = -1;
  int m_width = 0;
  int m_height = 0;
  int m_actual_width = 0;
  int m_actual_height = 0;
  int m_buf_count = 0;
  bool m_is_capture = false;        // 单平面 vs 多平面
  v4l2_buf_type m_v4l2_buf_type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
  std::vector<struct v4l2_buffer> m_buffers;       // V4L2 buffer信息
  std::vector<std::vector<void*>> m_mmap_buffers;   // mmap内存映射
  std::vector<size_t> m_mmap_lengths;               // 每个buffer的实际mmap长度（用于munmap）
  size_t m_plane_sizes[2] = {0, 0};
  std::vector<std::vector<size_t>> m_mmap_plane_lengths;  // 每个buffer每个plane的mmap长度（用于munmap）
  int m_decode_fail_count = 0;  // 解码失败计数（替代static，支持多实例）

  // 双缓冲生产者-消费者：reading_loop解码到producer slot，send_yuv从consumer slot读取
  // 解码直写slot省掉tmp_yuv中转memcpy，mutex只保护slot交换（~ns级）
  struct FrameSlot {
    std::vector<uint8_t> yuv;  // NV12帧数据
    uint64_t sof = 0;          // SOF时间戳 (DQBUF后的nanos_since_boot)
    uint64_t eof = 0;          // EOF时间戳 (解码完成后)
  };
  FrameSlot m_slots[2];
  int m_producer_idx = 0;     // 生产者写入的slot索引（仅生产者访问）
  int m_consumer_idx = 1;     // 消费者读取的slot索引（m_frame_mutex保护）
  std::mutex m_frame_mutex;   // 保护slot交换和消费者读取

public:
  CameraUSB() = default;
  ~CameraUSB();

  // 核心接口
  int init(const char *device_path, int w, int h, int framerate = 25);
  int start();
  int stop();

  // 生产者：V4L2采集+解码循环（独立线程运行）
  void reading_loop();

  // 消费者：将最新帧数据拷贝到VIPC buffer并发送+发消息
  void send_yuv(uint32_t frame_id, VisionIpcServer &vipc_server,
                PubMaster &pm, const char *msg_name,
                VisionStreamType stream_type);

  // 查询接口
  int get_width() const { return m_width; }
  int get_height() const { return m_height; }
  int get_actual_width() const { return m_actual_width; }
  int get_actual_height() const { return m_actual_height; }
  bool get_is_capture() const { return m_is_capture; }

  // 退出信号
  std::atomic<bool> m_do_exit{false};

  // 保存设备路径和帧率（reading_loop重初始化时用）
  std::string m_device_path;
  int m_framerate = 25;

private:
  // 内部辅助
  int open_device(const char *device_path);
  int set_format(int width, int height);
  int set_framerate(int fps);
  int request_buffers();
  int map_and_queue_buffers();
  int stream_on();
  int stream_off();
};

#endif
