#ifndef CAMERAD_HHH_
#define CAMERAD_HHH_

#include "common/util.h"
#include "cereal/messaging/messaging.h"
#include "msgq/visionipc/visionipc_server.h"
#include "msgq/visionipc/visionipc_client.h"
#include <list>
#include <vector>
#include <string>
#include <thread>
#include <memory>

// 完整定义（unique_ptr需要完整类型）
#include "tools/webcam/camera.h"

// 摄像头配置结构体（参考V8 camerad_thread.cc:24-37）
struct CameraConfig {
  std::string msg_name;
  VisionStreamType stream_type;
  std::string cam_id;
  std::string device_path;
  int width = 1920;
  int height = 1080;
  int framerate = 25;
  int actual_width = 1920;
  int actual_height = 1080;
  std::unique_ptr<CameraUSB> usb_camera;
};

class camerad {
public:
  ~camerad();
  void run();

  // 全局退出信号处理器（参考官方 ExitHandler）
  static ExitHandler do_exit;

private:
  std::list<CameraConfig> m_camera_configs;
};

#endif
