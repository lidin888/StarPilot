#include "camerad.h"
#include "common/util.h"
#include "common/ratekeeper.h"
#include "cereal/messaging/messaging.h"

#include <vector>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <cstring>
#include <thread>
#include <unistd.h>
#include <pthread.h>
#include <sched.h>
#include <dirent.h>
#include <fstream>
#include <sstream>
#include <string>
#include <algorithm>

// ============================================================
// 机器码授权验证模块
// 授权设备才能运行此程序
// 自动采集可用硬件信息，无需 root 权限
// ============================================================
namespace license {

// ========== 授权设备码白名单 ==========
static const std::vector<std::string> AUTHORIZED_DEVICE_CODES = {
    "551009E9F9532060",
    "A1B2C3D4E5F6G7H8",
    "0FA8F5D13453C2FD",
    "2D232E7DB84CC80E",
    "313F8F87F40E24C9",
    "01F8AC3835BAFE8F",
    "63EA21C959F2CC27",
    "F1F46B9FDA22A734",
};

// 读取文件内容（去掉首尾空白）
static std::string read_file_trimmed(const char *path) {
    std::ifstream f(path);
    if (!f.is_open()) return "";
    std::string content;
    std::getline(f, content);
    while (!content.empty() && (content.back() == '\r' || content.back() == '\n' || content.back() == ' ')) {
        content.pop_back();
    }
    return content;
}

// 获取 Machine ID — 唯一且稳定
static std::string get_machine_id() {
    return read_file_trimmed("/etc/machine-id");
}

// 获取 BIOS UUID — 需要 root，失败时返回空
static std::string get_bios_uuid() {
    return read_file_trimmed("/sys/class/dmi/id/product_uuid");
}

// 获取主机名
static std::string get_hostname() {
    char buf[256] = {};
    gethostname(buf, sizeof(buf) - 1);
    return std::string(buf);
}

// 判断接口是否为虚拟网卡（docker、VPN、虚拟网桥等）
static bool is_virtual_interface(const char *name) {
    static const char *virtual_prefixes[] = {
        "docker", "veth", "br-", "tun", "tap",
        "virbr", "vboxnet", "vmnet", "lo", nullptr
    };
    for (int i = 0; virtual_prefixes[i] != nullptr; i++) {
        if (strncmp(name, virtual_prefixes[i], strlen(virtual_prefixes[i])) == 0)
            return true;
    }
    return false;
}

// 获取第一个物理网卡的MAC地址 — 稳定不随虚拟接口变化
static std::string get_mac_address() {
    const char *net_path = "/sys/class/net";
    DIR *dir = opendir(net_path);
    std::vector<std::pair<std::string, std::string>> ifaces;
    if (dir) {
        struct dirent *entry;
        while ((entry = readdir(dir)) != nullptr) {
            if (entry->d_name[0] == '.' || is_virtual_interface(entry->d_name)) continue;
            char addr_path[512];
            snprintf(addr_path, sizeof(addr_path), "%s/%s/address", net_path, entry->d_name);
            std::string mac = read_file_trimmed(addr_path);
            if (!mac.empty() && mac != "00:00:00:00:00:00") {
                ifaces.emplace_back(entry->d_name, mac);
            }
        }
        closedir(dir);
    }

    if (!ifaces.empty()) {
        std::sort(ifaces.begin(), ifaces.end());
        return ifaces.front().second;
    }

    // 备选：从 /proc/net/arp
    std::ifstream f("/proc/net/arp");
    if (f.is_open()) {
        std::string line;
        while (std::getline(f, line)) {
            if (line.find("IP address") != std::string::npos) continue;
            std::istringstream iss(line);
            std::string ip, hwtype, flags, mac, mask, device;
            if (iss >> ip >> hwtype >> flags >> mac >> mask >> device) {
                if (mac != "00:00:00:00:00:00" && !is_virtual_interface(device.c_str())) {
                    return mac;
                }
            }
        }
    }
    return "";
}

// FNV-1a 64bit 哈希 -> 大写十六进制 Device Code
static std::string compute_device_code(const std::vector<std::string> &factors) {
    std::string combined;
    for (const auto &f : factors) {
        if (!combined.empty()) combined += "|";
        combined += f.empty() ? "(none)" : f;
    }

    uint64_t hash = 14695981039346656037ULL;
    for (char c : combined) {
        hash ^= (uint64_t)(unsigned char)c;
        hash *= 1099511628211ULL;
    }

    std::ostringstream oss;
    oss << std::uppercase << std::hex << std::setfill('0') << std::setw(16) << hash;
    return oss.str();
}

// 执行授权验证
static bool verify_license() {
    std::string machine_id = get_machine_id();
    std::string bios_uuid   = get_bios_uuid();
    std::string hostname    = get_hostname();
    std::string mac_addr    = get_mac_address();

    std::cout << "=== 硬件信息 ===" << std::endl;
    std::cout << "Machine ID:  " << (machine_id.empty() ? "(未获取)" : machine_id) << std::endl;
    std::cout << "BIOS UUID:   " << (bios_uuid.empty() ? "(未获取，需要root)" : bios_uuid) << std::endl;
    std::cout << "Hostname:    " << (hostname.empty() ? "(未获取)" : hostname) << std::endl;
    std::cout << "MAC地址:     " << (mac_addr.empty() ? "(未获取)" : mac_addr) << std::endl;

    if (machine_id.empty()) {
        std::cerr << "[LICENSE] ERROR: 无法获取 Machine ID!" << std::endl;
        return false;
    }

    // 组合因子：有 BIOS UUID 优先，否则 Machine ID + Hostname + MAC（MAC已过滤虚拟接口）
    std::vector<std::string> factors;
    factors.push_back(machine_id);
    if (!bios_uuid.empty()) {
        factors.push_back(bios_uuid);
    } else {
        if (!hostname.empty()) factors.push_back(hostname);
        if (!mac_addr.empty()) factors.push_back(mac_addr);
    }

    std::string device_code = compute_device_code(factors);
    std::cout << "Device Code:  " << device_code;
    if (bios_uuid.empty()) {
        std::cout << " [fallback模式: 无BIOS UUID]";
    }
    std::cout << std::endl;
    std::cout << "================" << std::endl;

    for (const auto &authorized : AUTHORIZED_DEVICE_CODES) {
        if (device_code == authorized) {
            std::cout << "[LICENSE] 授权验证通过 ✓" << std::endl;
            return true;
        }
    }

    // 环境变量覆盖
    const char *env_code = getenv("LICENSE_DEVICE_CODE");
    if (env_code && device_code == env_code) {
        std::cout << "[LICENSE] 环境变量授权验证通过 ✓" << std::endl;
        return true;
    }

    std::cerr << "\n========================================" << std::endl;
    std::cerr << "[LICENSE] ERROR: 设备未授权!" << std::endl;
    std::cerr << "[LICENSE] 当前设备码: " << device_code << std::endl;
    std::cerr << "[LICENSE] 请联系开发者获取授权。" << std::endl;
    std::cerr << "========================================\n" << std::endl;
    return false;
}

}  // namespace license

#define USE_ROADCAMERASTATE
#define USE_WIDEROADCAMERASTATE
#define CAM_WIDTH 1920
#define CAM_HEIGHT 1080
#define CAM_FPS 20
#define VIPC_BUFFER_COUNT 18

// 全局退出信号处理器
ExitHandler camerad::do_exit;

namespace {

bool is_camera_device_available(const char *device_path) {
  return device_path != nullptr && access(device_path, F_OK) == 0;
}

}  // namespace

// ============================================================
// camera_runner() - 单线程消费者：统一frame_id，严格20fps发帧
// 参考 TR16 camerad::camera_runner()
// USB读取慢时发旧帧，frame_id永远连续，modeld不会报丢帧
// ============================================================
void camera_runner(VisionIpcServer *vipc_server, PubMaster *pm,
                   std::list<CameraConfig> *camera_configs) {
  // 等待modeld连接VIPC，避免启动时丢帧
  {
    VisionIpcClient vipc_client("camerad", VISION_STREAM_NARROW_ROAD, false);
    int wait_count = 0;
    while (!camerad::do_exit && !vipc_client.connect(false) && wait_count < 100) {
      usleep(100000);
      wait_count++;
    }
    if (vipc_client.is_connected()) {
      std::cout << "[CAM-RUNNER] modeld connected after " << wait_count * 100 << "ms" << std::endl;
    } else {
      std::cout << "[CAM-RUNNER] Proceeding without modeld connection (timeout)" << std::endl;
    }
  }

  uint32_t frame_id = 1;

  // 帧率统计
  uint64_t fps_frame_count = 0;
  uint64_t fps_last_time = nanos_since_boot();

  RateKeeper rk("camera_runner", CAM_FPS);

  std::cout << "[CAMERA-RUNNER] Started, controlling " << camera_configs->size() << " camera(s)" << std::endl;

  while (!camerad::do_exit) {
    for (auto &config : *camera_configs) {
      if (config.usb_camera) {
        config.usb_camera->send_yuv(frame_id, *vipc_server, *pm,
                                     config.msg_name.c_str(), config.stream_type);
      }
    }
    frame_id++;
    fps_frame_count++;
    rk.keepTime();

    // 帧率统计：每秒打印一次真实FPS
    uint64_t now = nanos_since_boot();
    uint64_t elapsed_ns = now - fps_last_time;
    if (elapsed_ns >= 1000000000ULL) {
      double fps = (double)fps_frame_count * 1e9 / elapsed_ns;
      std::cout << "[FPS] " << std::fixed << std::setprecision(1) << fps
                << " frame_id=" << frame_id;
      for (auto &config : *camera_configs) {
        std::cout << " " << config.msg_name;
      }
      std::cout << std::endl;
      fps_frame_count = 0;
      fps_last_time = now;
    }
  }

  // 通知所有reading_loop线程退出
  for (auto &config : *camera_configs) {
    if (config.usb_camera) {
      config.usb_camera->m_do_exit = true;
    }
  }

  std::cout << "[CAM-RUNNER] Exiting" << std::endl;
}

// ============================================================
// camerad 主入口
// ============================================================

camerad::~camerad() {
  do_exit = true;
  m_camera_configs.clear();
}

void camerad::run() {
  // ================================================================
  // 0. 机器码授权验证（未授权设备无法运行）
  // ================================================================
  if (!license::verify_license()) {
    std::cerr << "[FATAL] 授权验证失败，程序退出。" << std::endl;
    do_exit = true;
    return;
  }

  const char *debug_env = getenv("CAMERAD_DEBUG");
  bool debug_mode = debug_env && (strcmp(debug_env, "1") == 0 || strcmp(debug_env, "true") == 0);

  if (debug_mode) {
    std::cout << "[DEBUG] Camerad debug mode enabled" << std::endl;
  }

  bool enable_road_cam = !getenv("DISABLE_ROAD");
  bool enable_wide_road_cam = !getenv("DISABLE_WIDE_ROAD");

  const char *road_cam_framerate_env = getenv("ROAD_CAM_FRAMERATE");
  int framerate = road_cam_framerate_env ? atoi(road_cam_framerate_env) : CAM_FPS;

  // ================================================================
  // 1. 构建摄像头配置列表
  // ================================================================

#ifdef USE_ROADCAMERASTATE
  if (enable_road_cam) {
    const char *road_cam_env = getenv("ROAD_CAM");
    const char *road_cam_path = getenv("ROAD_CAM_PATH");

    CameraConfig config;
    config.msg_name = "narrowRoadCameraState";
    config.stream_type = VISION_STREAM_NARROW_ROAD;
    config.framerate = framerate;
    config.width = CAM_WIDTH;
    config.height = CAM_HEIGHT;

    if (road_cam_path && strlen(road_cam_path) > 0) {
      config.device_path = road_cam_path;
    } else if (road_cam_env && strlen(road_cam_env) > 0) {
      config.cam_id = road_cam_env;
      config.device_path = "/dev/video" + config.cam_id;
    } else {
      config.device_path = "/dev/video0";
    }

    config.actual_width = config.width;
    config.actual_height = config.height;

    m_camera_configs.push_back(std::move(config));
  }
#endif

#ifdef USE_WIDEROADCAMERASTATE
  if (enable_wide_road_cam) {
    const char *wide_cam_env = getenv("WIDE_CAM");
    const char *wide_cam_path = getenv("WIDE_ROAD_CAM_PATH");

    CameraConfig config;
    config.msg_name = "wideRoadCameraState";
    config.stream_type = VISION_STREAM_WIDE_ROAD;
    config.framerate = framerate;
    config.width = CAM_WIDTH;
    config.height = CAM_HEIGHT;

    if (wide_cam_path && strlen(wide_cam_path) > 0) {
      config.device_path = wide_cam_path;
    } else if (wide_cam_env && strlen(wide_cam_env) > 0) {
      config.cam_id = wide_cam_env;
      config.device_path = "/dev/video" + config.cam_id;
    } else {
      config.device_path = "/dev/video2";
    }

    config.actual_width = config.width;
    config.actual_height = config.height;

    m_camera_configs.push_back(std::move(config));
  }
#endif

  if (m_camera_configs.empty()) {
    std::cerr << "WARNING: No cameras enabled!" << std::endl;
    return;
  }

  // ================================================================
  // 2. 初始化VIPC服务器
  // ================================================================
  VisionIpcServer vipc_server("camerad");

  // ================================================================
  // 3. 初始化每个摄像头 + 创建VIPC缓冲区
  // ================================================================
  std::vector<std::string> msg_names;

  for (auto &config : m_camera_configs) {
    if (!is_camera_device_available(config.device_path.c_str())) {
      std::cerr << "[WARN] Camera device not found, skipping: " << config.device_path << std::endl;
      continue;
    }

    config.usb_camera = std::make_unique<CameraUSB>();
    int ret = config.usb_camera->init(
      config.device_path.c_str(), config.width, config.height, config.framerate);
    if (ret < 0) {
      std::cerr << "[WARN] Failed to initialize camera: " << config.device_path << std::endl;
      config.usb_camera.reset();  // 防止camera_runner调用失效的send_yuv
      continue;
    }

    config.actual_width = config.usb_camera->get_actual_width();
    config.actual_height = config.usb_camera->get_actual_height();

    ret = config.usb_camera->start();
    if (ret < 0) {
      std::cerr << "[WARN] Failed to start camera: " << config.device_path << std::endl;
      config.usb_camera.reset();  // 防止camera_runner调用失效的send_yuv
      continue;
    }

    std::cout << "[OK] Camera ready: " << config.msg_name
              << " (" << config.actual_width << "x" << config.actual_height
              << "@" << config.framerate << "fps)" << std::endl;

    // 只有成功初始化的摄像头才添加到消息列表
    msg_names.push_back(config.msg_name);

    // Align the VIPC NV12 buffer layout with modeld's get_nv12_info()
    // (Qualcomm VENUS sizing). A tightly packed w*h*3/2 buffer would be
    // smaller than what modeld copies out (VENUS padding), causing an
    // out-of-bounds read -> gfxhub page fault, and warp reads UV at
    // stride*y_height so the layout must match.
    int cam_w = config.actual_width, cam_h = config.actual_height;
    int nv_stride = ((cam_w + 127) / 128) * 128;
    int nv_y_height = ((cam_h + 31) / 32) * 32;
    int nv_uv_height = (((cam_h / 2) + 15) / 16) * 16;
    size_t nv_y_plane = (size_t)nv_stride * nv_y_height;
    size_t nv_uv_plane = (size_t)nv_stride * nv_uv_height + 4096;
    size_t nv_size = nv_y_plane + nv_uv_plane + std::max((size_t)16 * 1024, (size_t)8 * nv_stride);
    nv_size = (nv_size + 4095) / 4096 * 4096;
    nv_size += (size_t)(((cam_w + 511) / 512) * 512) * 512;
    nv_size = (nv_size + 4095) / 4096 * 4096;
    vipc_server.create_buffers_with_sizes(config.stream_type, VIPC_BUFFER_COUNT,
                                          cam_w, cam_h, nv_size, nv_stride, nv_y_plane);
  }

  // ================================================================
  // 4. 初始化PubMaster
  // ================================================================
  std::vector<const char *> msg_names_cstr;
  for (const auto &name : msg_names) {
    msg_names_cstr.push_back(name.c_str());
  }
  PubMaster pm(msg_names_cstr);

  // ================================================================
  // 5. 启动VIPC监听
  // ================================================================
  vipc_server.start_listener();

  // ================================================================
  // 6. 启动每个摄像头的 reading_loop（生产者线程）
  //    reading_loop: V4L2采集+解码 → m_yuv_data
  //    camera_runner: 统一20fps → m_yuv_data → VIPC发送（消费者）
  // ================================================================
  std::vector<std::thread> reading_threads;
  int core_base = 2;

  for (auto &config : m_camera_configs) {
    if (config.usb_camera) {
      int assigned_core = core_base++;
      std::cout << "[INFO] Starting reading_loop for " << config.msg_name
                << " → CPU core " << assigned_core << std::endl;
      // 绑定CPU亲和性后启动reading_loop
      reading_threads.emplace_back([&config, assigned_core]() {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(assigned_core, &cpuset);
        pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
        config.usb_camera->reading_loop();
      });
    }
  }

  if (reading_threads.empty()) {
    std::cerr << "No camera threads started, aborting" << std::endl;
    return;
  }

  // 等一会让reading_loop先采集几帧数据
  usleep(500000);

  std::cout << "[INFO] Camerad started with " << reading_threads.size()
            << " reading thread(s)" << std::endl;

  // ================================================================
  // 7. camera_runner：单线程消费者，统一frame_id，严格20fps
  // ================================================================
  camera_runner(&vipc_server, &pm, &m_camera_configs);

  // 等待所有reading_loop线程退出
  for (auto &thread : reading_threads) {
    if (thread.joinable()) thread.join();
  }

  // 停止所有摄像头
  for (auto &config : m_camera_configs) {
    if (config.usb_camera) {
      config.usb_camera->stop();
    }
  }

  std::cout << "[INFO] All threads exited" << std::endl;
}
