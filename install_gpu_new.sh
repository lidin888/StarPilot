#!/bin/bash
# =========================================================
# install_gpu_new.sh — AMD 平台 openpilot GPU 一键体检/安装（两条路自适应）
#
# 适用系统: Ubuntu 22.04 / 24.04 + AMD 显卡（含 APU 集显，如 780M / 890M）
#
# 本 fork 的 openpilot 有两套 GPU 后端，脚本按下面两条自动判断/安装：
#
#   路线 A · tinygrad CL 后端（轻量，只要 OpenCL；--cl-only 时只走这条）
#     - 依赖：OpenCL 运行时（Mesa rusticl / ROCm OpenCL 任一即可）
#     - 产物：tinygrad pkl（scons 自动编），无需 MIGraphX
#     - 特点：装起来快，兼容性好；大模型性能一般（本机 766MB 大模型 ~16.9fps）
#
#   路线 B · MIGraphX 后端（默认：检测不到 ROCm 就装，需要 ROCm）
#     - 依赖：ROCm 全栈 + migraphx 包（下载数 GB，装完占磁盘 ~20 GB）
#     - 产物：.mxr（scons 自动编，需 ROCm 探测通过）
#     - 特点：大模型性能明显更好（本机实测比 tinygrad CL 快 ~3.7x，23fps 过 20Hz 线）
#
# 用法:
#   ./install_gpu_new.sh --check-only          # 只体检（先跑这个，不需要 root）
#   sudo ./install_gpu_new.sh -y               # 全自动（默认）：缺 OpenCL 装 OpenCL，缺 ROCm 装 ROCm
#   sudo ./install_gpu_new.sh -y --cl-only     # 只要 OpenCL（路线 A），不装 ROCm
#   sudo ./install_gpu_new.sh -y --openpilot-dir /path/to/openpilot
#                                              # 顺带把该目录 venv 配好（可 import migraphx）
#   sudo ./install_gpu_new.sh -y --dry-run     # 只打印会执行什么，不实际安装
#   sudo ./install_gpu_new.sh -y --no-pause    # 结束后不等回车（默认在交互终端下会等）
#   sudo ./install_gpu_new.sh -y --rocm-version 7.2.2
#                                              # 指定 ROCm 版本（默认 auto：已装 7.1.x/7.2.x 则沿用，
#                                              # 其他版本则卸载重装 7.2.2；latest 追最新）
#                                              # （--with-rocm 保留，等价于默认行为）
#
# 注: 默认 auto 会沿用已装的 7.1.x / 7.2.x 版本（只补 migraphx 包，几秒完成），不会硬塞第二套。
#     其他版本会自动卸载旧版后重装 7.2.2（卸载动作在用户确认之后才执行）。
#
# 安全说明: 安装一律带 --no-dkms —— 不替换系统内核自带的 amdgpu 驱动
#           （避免在别人机器上装 DKMS 内核模块导致黑屏/启动问题）。
#
# 说明: 若系统已存在可用 OpenCL（如 mesa rusticl / 其它厂商驱动），检测通过后跳过安装。
# 说明: 编 .mxr 的 compile_migraphx.py 由 SConscript 用 /usr/bin/python3（不是 venv）调用，
#       需要 numpy + onnx(IR>=10)。本脚本会检查并在缺失时补装，否则 scons 会在 74% 处
#       报 ModuleNotFoundError: No module named 'numpy' 并整体构建失败。
# =========================================================

set -uo pipefail

# ---------------- 颜色 ----------------
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

print_info()    { echo -e "${BLUE}[信息] $1${NC}"; }
print_success() { echo -e "${GREEN}[成功] $1${NC}"; }
print_warning() { echo -e "${YELLOW}[警告] $1${NC}"; }
print_error()   { echo -e "${RED}[错误] $1${NC}"; }

# SUDO 由 check_root 赋值；--check-only 等路径可能先于 check_root 使用，必须预初始化
SUDO=""

# ---------------- 结束前暂停 ----------------
# 双击 .sh / 从快捷方式启动时，脚本一退出终端窗口就关掉，输出一闪而过看不到。
# 交互式终端（stdin/stdout 都是 TTY）下结束前等一次回车；管道/CI 里不阻塞。
# 需要跳过时用 --no-pause 或环境变量 NO_PAUSE=1。
PAUSE_ON_EXIT=1
pause_on_exit() {
    local rc=$?
    [ "$PAUSE_ON_EXIT" = "1" ] || return $rc
    if [ -t 0 ] && [ -t 1 ]; then
        echo ""
        read -r -p "按回车键退出（本次返回码 $rc）..." _ || true
    elif [ "$rc" != "0" ]; then
        print_error "脚本以返回码 $rc 退出（非交互环境，不暂停）"
    fi
    return $rc
}

# ---------------- 参数解析 ----------------
ASSUME_YES=0
CHECK_ONLY=0
WITH_ROCM=1          # 默认：检测不到 ROCm 就装（--cl-only 关闭，只走路线 A）
DRY_RUN=0
DEFAULT_ROCM_VERSION="7.2.2"   # 没装 ROCm 时装这个版本（7.2.2 / MIGraphX 2.15 已在 gfx1103 新机实测通过）
ROCM_VERSION="auto"            # auto = 已装什么用什么，避免两套 /opt/rocm-* 混杂
ROCM_VERSION_EXPLICIT=0        # 用户是否显式指定了版本（显式指定才做冲突拒绝）
OPENPILOT_DIR=""
while [ $# -gt 0 ]; do
    case "$1" in
        -y|--yes)                    ASSUME_YES=1 ;;
        --check-only)                CHECK_ONLY=1 ;;
        --with-rocm|--with-migraphx) WITH_ROCM=1 ;;
        --cl-only|--no-rocm|--opencl-only) WITH_ROCM=0 ;;
        --dry-run)                   DRY_RUN=1 ;;
        --pause)                     PAUSE_ON_EXIT=1 ;;
        --no-pause)                  PAUSE_ON_EXIT=0 ;;
        --rocm-version)              shift; ROCM_VERSION="${1:-}"; ROCM_VERSION_EXPLICIT=1 ;;
        --rocm-version=*)            ROCM_VERSION="${1#*=}";       ROCM_VERSION_EXPLICIT=1 ;;
        --openpilot-dir)             shift; OPENPILOT_DIR="${1:-}" ;;
        --openpilot-dir=*)           OPENPILOT_DIR="${1#*=}" ;;
        -h|--help)                   PAUSE_ON_EXIT=0; sed -n '2,42p' "$0"; exit 0 ;;
        *) print_warning "忽略未知参数: $1" ;;
    esac
    shift
done
[ "${NO_PAUSE:-0}" = "1" ] && PAUSE_ON_EXIT=0
trap pause_on_exit EXIT

# ---------------- 工具检测 ----------------
need_cmd() {
    if ! command -v "$1" >/dev/null 2>&1; then
        print_error "缺少必要工具: $1 (请先安装后重试)"
        return 1
    fi
}

check_tools() {
    local missing=0
    if ! command -v curl >/dev/null 2>&1 && ! command -v wget >/dev/null 2>&1; then
        print_error "缺少下载工具: curl 或 wget 至少要装一个"
        missing=1
    fi
    for t in grep gpg dpkg; do
        need_cmd "$t" || missing=1
    done
    return $missing
}

# ---------------- apt / dpkg 锁等待 ----------------
# 机器上常有 unattended-upgrades 或用户手动 apt 在跑；直接调用会报
# "E: 无法获得锁 /var/lib/dpkg/lock-frontend"（amdgpu-install 内部也走 apt）。
# 这里等持锁进程结束（默认最多 300 秒），超时则明确报错。
#
# 注意：不能按 'unattended-upgrade' 模糊匹配 ——
#   /usr/share/unattended-upgrades/unattended-upgrade-shutdown --wait-for-signal
# 是常驻守护进程（不持锁、开机后一直在），按名字匹配会导致永远等到超时。
# 只匹配真正会持锁的 apt-get / apt / dpkg，以及 unattended-upgrades 本体（路径精确）。
apt_busy_pids() {
    {
        pgrep -x apt-get
        pgrep -x apt
        pgrep -x dpkg
        pgrep -f '/usr/share/unattended-upgrades/unattended-upgrades( |$)'
    } 2>/dev/null | sort -u
}

# dpkg 被中断（上次 apt/dpkg 被杀或中途重启）后，任何 apt 操作都会直接报
# "E: dpkg 被中断，您必须手工运行 'sudo dpkg --configure -a'"。
# 这里检测并自动修复；修不好就中止，避免后续步骤连环失败。
ensure_dpkg_consistent() {
    local audit
    audit=$($SUDO dpkg --audit 2>&1 || true)
    [ -z "$audit" ] && return 0
    print_warning "dpkg 处于中断/未配置状态，先执行 dpkg --configure -a 修复..."
    echo "$audit" | sed 's/^/    /'
    # 非交互：遇到配置文件冲突一律保留现有版本，避免卡在 (Y/I/N/O/D/Z) 提示
    # 注意用 env 传环境变量：$SUDO 为空（root 运行）时，"$SUDO VAR=val cmd"
    # 会把 VAR=val 当成命令名（bash 的赋值前缀是词法识别，不认展开结果）
    if ! $SUDO env DEBIAN_FRONTEND=noninteractive dpkg --configure -a \
            -o Dpkg::Options::=--force-confdef -o Dpkg::Options::=--force-confold; then
        print_error "dpkg --configure -a 失败，请手动处理后重跑本脚本"
        return 1
    fi
    print_success "dpkg 状态已恢复"
    return 0
}

wait_for_apt_lock() {
    local timeout="${1:-300}" waited=0 pids list
    pids=$(apt_busy_pids)
    [ -z "$pids" ] && return 0
    print_warning "检测到其他 apt/dpkg 进程占用锁，等待其结束（最多 ${timeout}s）..."
    list=$(echo "$pids" | tr '\n' ',' | sed 's/,$//')
    ps -o pid,etime,cmd -p "$list" 2>/dev/null | sed 's/^/    /'
    while :; do
        sleep 3
        waited=$((waited + 3))
        pids=$(apt_busy_pids)
        [ -z "$pids" ] && break
        if [ "$waited" -ge "$timeout" ]; then
            print_error "等待 apt 锁超时（${timeout}s），占用进程："
            list=$(echo "$pids" | tr '\n' ',' | sed 's/,$//')
            ps -o pid,etime,cmd -p "$list" 2>/dev/null | sed 's/^/    /'
            print_error "手动查看: sudo fuser -v /var/lib/dpkg/lock-frontend"
            print_error "处理后重跑本脚本。"
            return 1
        fi
    done
    print_success "apt 锁已释放（等待 ${waited}s）"
    return 0
}

# ---------------- 系统检查 ----------------
check_ubuntu() {
    if ! grep -qi "ubuntu" /etc/os-release 2>/dev/null; then
        print_error "此脚本仅支持 Ubuntu 系统。"
        return 1
    fi
    if command -v lsb_release >/dev/null 2>&1; then
        CODENAME=$(lsb_release -cs)
    else
        CODENAME=$(. /etc/os-release && echo "${VERSION_CODENAME:-}")
    fi
    print_info "检测到系统: Ubuntu ${CODENAME:-?}"
    if [ "$CODENAME" != "noble" ] && [ "$CODENAME" != "jammy" ]; then
        print_warning "当前系统为 ${CODENAME:-未知}, 官方仓库可能没有对应 ROCm 包。"
        print_warning "本脚本针对 24.04(noble) / 22.04(jammy) 优化。"
        if [ "$ASSUME_YES" != "1" ] && [ "$CHECK_ONLY" != "1" ]; then
            read -r -p "是否继续尝试? (y/N): " -n 1
            echo
            if [[ ! $REPLY =~ ^[Yy]$ ]]; then
                exit 1
            fi
        fi
    fi
    return 0
}

check_root() {
    if [ "$(id -u)" -eq 0 ]; then
        SUDO=""
        return 0
    fi
    if command -v sudo >/dev/null 2>&1; then
        SUDO="sudo"
        print_warning "非 root 运行, 将使用 sudo 执行安装。"
        return 0
    fi
    if [ "$CHECK_ONLY" = "1" ]; then
        SUDO=""
        print_warning "非 root 且无 sudo: 仅做体检, 跳过一切安装动作。"
        return 0
    fi
    print_error "需要 root 权限或 sudo。"
    return 1
}

# ---------------- OpenCL 检测 ----------------
install_clinfo() {
    [ -n "${SUDO:-}" ] || [ "$(id -u)" -eq 0 ] || return 0
    if ! command -v clinfo >/dev/null 2>&1; then
        print_info "安装 clinfo 检测工具..."
        $SUDO apt-get update >/dev/null 2>&1 || true
        $SUDO apt-get install -y clinfo >/dev/null 2>&1 && {
            print_success "clinfo 已安装"
            return 0
        }
        print_warning "clinfo 安装失败, 将使用 /etc/OpenCL/vendors 方式检测"
    fi
}

check_opencl() {
    if command -v clinfo >/dev/null 2>&1; then
        local clout
        clout=$(clinfo -l 2>/dev/null || true)
        if [ -n "$clout" ]; then
            print_success "OpenCL 驱动已可用:"
            echo "$clout" | sed 's/^/    /'
            return 0
        fi
    fi
    local icd_files=""
    icd_files=$(ls /etc/OpenCL/vendors/*.icd 2>/dev/null; find /opt/rocm -path "*/etc/OpenCL/vendors/*.icd" 2>/dev/null || true)
    if [ -n "$icd_files" ]; then
        print_success "检测到 OpenCL ICD 文件:"
        echo "$icd_files" | sed 's/^/    /'
        print_warning "已发现 ICD, 但 clinfo 未能列出设备, 可能需要重新登录使权限生效。"
        return 0
    fi
    return 1
}

# 新版 ROCm(7.1x+) 把 ICD 装在 /opt/rocm/*/etc/OpenCL/vendors/ 而非标准目录,
# OpenCL ICD loader 只扫描 /etc/OpenCL/vendors/ 与 /usr/share/OpenCL/vendors/。
fix_icd_links() {
    local rocm_icd libname abslib rocm_root target libdir
    $SUDO mkdir -p /etc/OpenCL/vendors 2>/dev/null || true
    while IFS= read -r rocm_icd; do
        [ -n "$rocm_icd" ] || continue
        rocm_root=$(dirname "$(dirname "$(dirname "$(dirname "$rocm_icd")")")")
        libname=$(cat "$rocm_icd" 2>/dev/null | tr -d ' \t\r\n' || true)
        [ -n "$libname" ] || continue
        abslib=""
        if [[ "$libname" != /* ]]; then
            for libdir in \
                "$rocm_root/lib/opencl" "$rocm_root/lib64/opencl" \
                "$rocm_root/lib" "$rocm_root/lib64" \
                "/opt/rocm/lib" "/opt/rocm/lib64"; do
                if [ -f "$libdir/$libname" ]; then abslib="$libdir/$libname"; break; fi
            done
        else
            abslib="$libname"
        fi
        target="/etc/OpenCL/vendors/$(basename "$rocm_icd")"
        if [ -n "$abslib" ] && [ -f "$abslib" ]; then
            echo "$abslib" | $SUDO tee "$target" >/dev/null
            print_success "ICD 已链接: $target -> $abslib"
        else
            $SUDO cp -f "$rocm_icd" "$target" 2>/dev/null || true
            print_warning "ICD 已复制但未解析到绝对库路径: $rocm_icd"
        fi
    done < <(find /opt/rocm -path "*/etc/OpenCL/vendors/*.icd" 2>/dev/null || true)
}

# ---------------- ROCm / MIGraphX 探测 ----------------
ROCM_DIR=""
ROCM_VER=""
MGX_VER=""

detect_rocm() {
    local d
    ROCM_DIR=""
    ROCM_VER=""
    for d in $(ls -d /opt/rocm /opt/rocm-* 2>/dev/null | sort -Vr); do
        if [ -d "$d" ]; then
            ROCM_DIR=$(readlink -f "$d")
            [ -f "$ROCM_DIR/.info/version" ] && ROCM_VER=$(cat "$ROCM_DIR/.info/version" 2>/dev/null)
            break
        fi
    done
    [ -n "$ROCM_DIR" ] && return 0 || return 1
}

# 用系统 python3 探测 migraphx（这是 openpilot 运行时真正会用的那份）
detect_migraphx() {
    local out
    MGX_VER=""
    out=$(/usr/bin/python3 -c "import migraphx; print(getattr(migraphx,'__version__','?'))" 2>/dev/null || true)
    if [ -z "$out" ]; then
        out=$(python3 -c "import migraphx; print(getattr(migraphx,'__version__','?'))" 2>/dev/null || true)
    fi
    if [ -n "$out" ]; then
        MGX_VER="$out"
        return 0
    fi
    return 1
}

# migraphx 模块的真实目录（问系统 python 要，版本无关；问不到时兜底 /opt/rocm/lib）
# 注意：模块在 $ROCM/lib/ 下（migraphx.cpython-31x-*.so），不在 lib/python3.x/site-packages
migx_module_dir() {
    local p
    p=$(/usr/bin/python3 -c "import migraphx, os; print(os.path.dirname(os.path.abspath(migraphx.__file__)))" 2>/dev/null || true)
    [ -n "$p" ] && { echo "$p"; return; }
    detect_rocm && echo "$ROCM_DIR/lib"
}

# ---------------- 系统 python 编译依赖（编 .mxr 用） ----------------
# SConscript 调 compile_migraphx.py 用的是 /usr/bin/python3，不是仓库的 venv
# （openpilot/selfdrive/modeld/SConscript: MIGRAPHX_PYTHON -> /usr/bin/python3 -> which python3）。
# 缺 numpy/onnx 时 scons 会在 74% 处整体构建失败；而 apt 的 python3-onnx 是 1.14（IR 9），
# compile_migraphx.py 里写死 ir_version = 10，所以必须 onnx>=1.16 —— 只能走 pip。
py_build_deps_ok() {
    /usr/bin/python3 -c "import numpy, onnx; assert onnx.IR_VERSION >= 10" >/dev/null 2>&1
}

py_build_deps_detail() {
    /usr/bin/python3 -c "import numpy, onnx; print(f'numpy {numpy.__version__}, onnx {onnx.__version__}, IR {onnx.IR_VERSION}')" 2>/dev/null || true
}

# 系统 python 的 pip 是否可用（注意：终端里 venv 处于激活状态时，
# 裸 python3/pip 都指向 venv，装进去对 SConscript 没用 —— 必须用 /usr/bin/python3）
sys_pip_ok() {
    /usr/bin/python3 -m pip --version >/dev/null 2>&1
}

ensure_sys_pip() {
    sys_pip_ok && return 0
    print_warning "/usr/bin/python3 没有 pip，先装 python3-pip..."
    $SUDO apt-get install -y python3-pip >/dev/null 2>&1 || true
    sys_pip_ok && return 0
    print_warning "apt 装 pip 失败，尝试 ensurepip..."
    $SUDO /usr/bin/python3 -m ensurepip --upgrade >/dev/null 2>&1 || true
    sys_pip_ok
}

# 依次尝试默认源与国内镜像（这类机器上 PyPI 直连经常超时，不换源会以为"装不上"）
pip_install_system() {
    local idx
    ensure_sys_pip || return 1
    for idx in "" "https://pypi.tuna.tsinghua.edu.cn/simple" "https://mirrors.aliyun.com/pypi/simple"; do
        if [ -z "$idx" ]; then
            $SUDO /usr/bin/python3 -m pip install --break-system-packages --no-input \
                --timeout 30 --retries 1 --upgrade "$@" && return 0
        else
            print_warning "默认源失败，改用镜像: $idx"
            $SUDO /usr/bin/python3 -m pip install --break-system-packages --no-input \
                --timeout 30 --retries 1 -i "$idx" --upgrade "$@" && return 0
        fi
    done
    return 1
}

ensure_python_build_deps() {
    local detail
    if py_build_deps_ok; then
        detail=$(py_build_deps_detail)
        print_success "系统 python 编译依赖已就绪（${detail}）"
        return 0
    fi
    detail=$(py_build_deps_detail)
    print_info "补装系统 python 编译依赖（编 .mxr 用；当前: ${detail:-缺 numpy/onnx}）"
    print_info "注意：SConscript 用的是 /usr/bin/python3，装进 venv 无效。"
    # 已有可用的 numpy 就不动它（可能是 apt 装的 1.26），只补 onnx。
    # 但新版 onnx 可能要求 numpy>=2，pip 会去卸载 apt 的 numpy 而失败
    # （"Cannot uninstall numpy 1.26.4, RECORD file not found ... installed by debian"），
    # 整个安装事务随之回滚。所以两步走：先只装 onnx，失败再 --ignore-installed 并存安装。
    if pip_install_system 'onnx>=1.16'; then
        :
    else
        print_warning "直接装 onnx 失败（多半是 pip 想卸载 apt 的 numpy）→ 改用 --ignore-installed 并存安装..."
        pip_install_system --ignore-installed numpy 'onnx>=1.16' || {
            print_error "pip 安装失败（默认源和两个镜像都试过了）。"
            print_error "手动执行: sudo /usr/bin/python3 -m pip install --break-system-packages --ignore-installed -i https://pypi.tuna.tsinghua.edu.cn/simple 'numpy' 'onnx>=1.16'"
            return 1
        }
    fi
    if py_build_deps_ok; then
        detail=$(py_build_deps_detail)
        print_success "编译依赖已就绪（${detail}）"
        return 0
    fi
    print_error "系统 python 仍缺 numpy/onnx（或 onnx<1.16，即 IR<10）—— scons 编 .mxr 会失败"
    print_error "手动确认: /usr/bin/python3 -c \"import numpy, onnx; print(numpy.__version__, onnx.__version__, onnx.IR_VERSION)\""
    return 1
}

# ---------------- DKMS 残留检测 ----------------
# 本脚本一律用 --no-dkms（不新装 DKMS 模块，沿用内核自带的 amdgpu 驱动）。
# 但机器上若已经装过 amdgpu-dkms / rock-dkms，它们会优先于内核自带驱动被加载
# （典型坑：DKMS 里的驱动比内核自带的还旧，等于把驱动降级）。
# 注意：只检测 + 提示，绝不自动卸载 —— 本脚本要跑在别人的机器上。
DKMS_RESIDUE=""
DKMS_PKGS="amdgpu-dkms amdgpu-dkms-firmware rock-dkms rock-dkms-firmware"
detect_dkms_residue() {
    DKMS_RESIDUE=""
    local pkg out
    for pkg in $DKMS_PKGS; do
        out=$(dpkg -l "$pkg" 2>/dev/null | awk '/^ii/{print $2" "$3}' || true)
        [ -n "$out" ] && DKMS_RESIDUE="${DKMS_RESIDUE}${DKMS_RESIDUE:+; }${out}"
    done
    # 包已删但 dkms 树里还留着模块的情况
    if command -v dkms >/dev/null 2>&1; then
        out=$(dkms status 2>/dev/null | grep -iE '^(amdgpu|rock)' | sed 's/[,:].*//' | sort -u | paste -sd',' - || true)
        [ -n "$out" ] && DKMS_RESIDUE="${DKMS_RESIDUE}${DKMS_RESIDUE:+; }dkms status: ${out}"
    fi
    [ -n "$DKMS_RESIDUE" ]
}

# 数一下 openpilot 目录里已有哪些产物（判断 scons 编过什么）
count_openpilot_artifacts() {
    local dir="$1"
    local mxr pkl
    mxr=$(find "$dir/openpilot/selfdrive/modeld/models" "$dir/openpilot/sunnypilot/modeld_v2/models" -maxdepth 1 -name "*.mxr" 2>/dev/null | wc -l)
    pkl=$(find "$dir/openpilot/selfdrive/modeld/models" "$dir/openpilot/sunnypilot/modeld_v2/models" -maxdepth 1 \( -name "*.pkl" -o -name "*.pkl.chunkmanifest" \) 2>/dev/null | wc -l)
    echo "mxr=${mxr:-0} pkl=${pkl:-0}"
}

# ---------------- 环境体检报告 ----------------
report_env() {
    echo ""
    print_info "==================== 环境体检 ===================="

    # GPU 硬件
    local gpu_line
    gpu_line=$(lspci 2>/dev/null | grep -iE "vga|3d controller|display" | head -2 | sed -E 's/^[0-9a-f:.]+ //; s/^[^:]+: //' | paste -sd' | ' -)
    echo -e "  GPU      : ${gpu_line:-未识别}"

    # 用户组（render/video 缺了会看不到设备）
    if id -nG 2>/dev/null | grep -qw render && id -nG 2>/dev/null | grep -qw video; then
        echo -e "  用户组   : ${GREEN}video/render 已具备${NC}"
    else
        echo -e "  用户组   : ${YELLOW}缺 video/render${NC}（sudo usermod -a -G video,render \$USER 后重新登录）"
    fi

    # OpenCL
    if command -v clinfo >/dev/null 2>&1 && [ -n "$(clinfo -l 2>/dev/null || true)" ]; then
        echo -e "  OpenCL   : ${GREEN}可用${NC}  ($(clinfo -l 2>/dev/null | head -1))"
    elif ls /etc/OpenCL/vendors/*.icd >/dev/null 2>&1; then
        echo -e "  OpenCL   : ${YELLOW}有 ICD 文件但未列出设备（可能需要重新登录）${NC}"
    else
        echo -e "  OpenCL   : ${RED}不可用${NC}"
    fi

    # ROCm
    if detect_rocm; then
        local rocm3
        rocm3=$(printf '%s' "${ROCM_VER:-}" | grep -oE '^[0-9]+\.[0-9]+\.[0-9]+' || true)
        echo -e "  ROCm     : ${GREEN}已装 ${ROCM_VER:-?}${NC}  ($ROCM_DIR)"
        if [ -n "$rocm3" ] && [ "$rocm3" != "$ROCM_VERSION" ]; then
            echo -e "             与目标 ${ROCM_VERSION} 不同（本 fork 在 ${ROCM_VERSION} 验证过；换版本要先 sudo amdgpu-uninstall -y）"
        fi
    else
        echo -e "  ROCm     : ${YELLOW}未安装${NC}（只有 CL 路线可用）"
    fi

    # DKMS 残留（会顶掉内核自带的 amdgpu 驱动）
    if detect_dkms_residue; then
        echo -e "  DKMS     : ${YELLOW}发现残留模块包${NC} —— $DKMS_RESIDUE"
        echo -e "             内核自带的 amdgpu 驱动可能被它们顶掉（旧驱动优先加载）。"
        echo -e "             确认不需要后: sudo apt-get remove --purge amdgpu-dkms rock-dkms"
        echo -e "             然后重启。本脚本不会自动卸载。"
    else
        echo -e "  DKMS     : ${GREEN}无残留${NC}（走内核自带的 amdgpu 驱动）"
    fi

    # MIGraphX
    if detect_migraphx; then
        echo -e "  MIGraphX : ${GREEN}可用 ${MGX_VER}${NC}（系统 python3 可 import）"
    else
        echo -e "  MIGraphX : ${RED}不可用${NC}（需要 ROCm + migraphx 包）"
    fi

    # 系统 python 的编译依赖（编 .mxr 用；和 venv 无关）
    if py_build_deps_ok; then
        echo -e "  编译依赖 : ${GREEN}就绪${NC}  ($(py_build_deps_detail))"
    else
        local miss=""
        /usr/bin/python3 -c "import numpy" >/dev/null 2>&1 || miss="numpy"
        /usr/bin/python3 -c "import onnx" >/dev/null 2>&1 || miss="${miss:+$miss + }onnx"
        echo -e "  编译依赖 : ${YELLOW}缺 ${miss:-onnx}${NC}（scons 编 .mxr 会失败；sudo $0 -y 可自动补）"
    fi

    # openpilot（给了目录才检查）
    if [ -n "$OPENPILOT_DIR" ] && [ -d "$OPENPILOT_DIR" ]; then
        local art venv_state
        art=$(count_openpilot_artifacts "$OPENPILOT_DIR")
        if [ -d "$OPENPILOT_DIR/.venv" ]; then
            if "$OPENPILOT_DIR/.venv/bin/python3" -c "import migraphx" 2>/dev/null; then
                venv_state="${GREEN}venv 可 import migraphx${NC}"
            else
                # 运行时真正用 venv：系统 python 可用 ≠ venv 可用（.pth 未配时 MIGraphX 会被静默禁用）
                venv_state="${YELLOW}venv 不能 import migraphx${NC}（运行时会回退 pkl —— 用 --openpilot-dir 配置）"
            fi
        else
            venv_state="${YELLOW}未找到 .venv${NC}（先跑 tools/op.sh setup）"
        fi
        echo -e "  openpilot: $OPENPILOT_DIR"
        echo -e "            产物: $art  |  $venv_state"
    fi

    echo ""
    print_info "==================== 结论 ===================="
    if detect_migraphx; then
        print_success "可以走【路线 B · MIGraphX】：scons 会自动编 .mxr，运行时优先用它。"
        py_build_deps_ok || \
            print_warning "但系统 python 缺 numpy/onnx（或 onnx<1.16）—— scons 编 .mxr 会失败，跑 sudo $0 -y 自动补。"
        [ -n "$OPENPILOT_DIR" ] && [ -d "$OPENPILOT_DIR/.venv" ] && \
            ! "$OPENPILOT_DIR/.venv/bin/python3" -c "import migraphx" 2>/dev/null && \
            print_warning "但 venv 还 import 不到 migraphx —— 用 --openpilot-dir 再跑一次本脚本即可配好。"
    elif [ -n "$ROCM_DIR" ]; then
        print_warning "ROCm 在但 migraphx 不可用 → 装包: sudo apt-get install -y migraphx"
        print_warning "或重跑: sudo $0 -y --with-rocm"
    else
        print_warning "没有 ROCm → 只能走【路线 A · CL】：确保 OpenCL 可用即可，scons 会编 tinygrad pkl。"
        print_info "想让这台机器也跑 MIGraphX（大模型快 3x+）: sudo $0 -y   # 默认就会装 ROCm"
    fi
    echo ""
}

# ---------------- 让 openpilot 的 venv 能 import migraphx ----------------
# ROCm 装的 migraphx 不在 venv 里；不配的话 modeld 会静默禁用 MIGraphX 并回退 pkl。
configure_openpilot_venv() {
    local dir="$1"
    local venv="$dir/.venv"
    if [ ! -d "$venv" ]; then
        print_warning "未找到 $venv，跳过 venv 配置。"
        return 1
    fi
    # 模块真实目录：问系统 python 要（版本无关）；migraphx 本体在 lib/ 下，不在 python3.x/site-packages
    local moddir
    moddir=$(migx_module_dir)
    if [ -z "$moddir" ]; then
        print_warning "找不到 migraphx 模块目录（ROCm 未装或未安装 migraphx 包），跳过。"
        return 1
    fi
    local pysite pyver
    pysite=$(ls -d "$venv"/lib/python3.*/site-packages 2>/dev/null | tail -1)
    if [ -z "$pysite" ]; then
        print_warning "找不到 venv 的 site-packages，跳过。"
        return 1
    fi
    pyver=$(basename "$(dirname "$pysite")")   # 例如 python3.12
    # 两条路径都写：模块所在目录（必有）+ 其下的对应 python 版本 site-packages（rocpd 等组件，可能不存在也无妨）。
    # 注意必须基于 moddir 拼（migx_module_dir 走 python 探测时不调用 detect_rocm，ROCM_DIR 可能是空的）
    printf '%s\n%s\n' "$moddir" "$moddir/$pyver/site-packages" > "$pysite/migraphx_rocm.pth"
    print_success "已写入 $pysite/migraphx_rocm.pth"
    if "$venv/bin/python3" -c "import migraphx" 2>/dev/null; then
        print_success "验证通过: venv 现在可以 import migraphx"
    else
        # 常见原因：venv 的 python 版本与 ROCm 编译的 ABI 不匹配（如 venv 3.11 vs ROCm 只有 3.12/3.13）。
        # ABI 探测基于 moddir（python 探测成功时 ROCM_DIR 是空的，不能用它）
        local vpy rpy
        vpy=$("$venv/bin/python3" -V 2>/dev/null | awk '{print $2}')
        rpy=$(ls "$moddir"/migraphx.cpython-3*.so 2>/dev/null | grep -oE 'cpython-3[0-9]+' | sort -u | tr '\n' ' ')
        print_warning "验证失败: venv($vpy) 仍不能 import migraphx（ROCm 提供 ABI: ${rpy:-未知}）"
        [ -n "$rpy" ] && print_warning "python ABI 不匹配时：重建 venv 用 ROCm 支持的版本（当前 ROCm 有: $rpy）"
    fi
}

# ---------------- 版本 / 包探测 ----------------
# auto 模式：已装 ROCm 就沿用它（只补 migraphx 包），没有才装 DEFAULT_ROCM_VERSION。
# 这样在别人机器上（常见是已经装过 7.2.x）+ 本脚本不会因为"目标版本与已装不一致"直接失败，
# 也不会为了追一个版本差异去降级 20GB 全栈。
resolve_rocm_version() {
    [ "$ROCM_VERSION" = "auto" ] || return 0
    if detect_rocm; then
        local have_mm have3
        have3=$(printf '%s' "${ROCM_VER:-}" | grep -oE '^[0-9]+\.[0-9]+\.[0-9]+' || true)
        have_mm=$(printf '%s' "${ROCM_VER:-}" | grep -oE '^[0-9]+\.[0-9]+' || true)
        if [ -n "$have3" ]; then
            if [ "$have_mm" = "7.1" ] || [ "$have_mm" = "7.2" ]; then
                # 7.1.x / 7.2.x 系列 → 沿用（均已实测通过）
                ROCM_VERSION="$have3"
                print_info "检测到已装 ROCm $have3（${have_mm}.x 系列，$ROCM_DIR）→ 沿用该版本"
            else
                # 其他版本（7.3+、8.x、6.x 等）→ 卸载旧版后安装 7.1.x
                print_warning "检测到 ROCm $have3（${have_mm}.x 系列，非 7.1/7.2）→ 将卸载旧版并安装 ${DEFAULT_ROCM_VERSION}"
                ROCM_VERSION="$DEFAULT_ROCM_VERSION"
            fi
            return 0
        fi
    fi
    ROCM_VERSION="$DEFAULT_ROCM_VERSION"
    print_info "未检测到已装 ROCm → 安装 ${ROCM_VERSION}"
}

get_latest_rocm() {
    # 默认装 7.2.2（MIGraphX 2.15 已在 gfx1103 新机实测通过；更新的版本有 gfx1103
    # 被移出支持列表的风险，追最新有跑不了的风险）。--rocm-version latest 可显式追新。
    if [ "$ROCM_VERSION" = "latest" ]; then
        print_info "探测 repo.radeon.com 最新 ROCm 版本..."
        local page
        if command -v curl >/dev/null 2>&1; then
            page=$(curl -fsSL --max-time 30 "https://repo.radeon.com/amdgpu-install/" 2>/dev/null || true)
        else
            page=$(wget -qO- --timeout=30 "https://repo.radeon.com/amdgpu-install/" 2>/dev/null || true)
        fi
        ROCM_VER=$(echo "$page" | grep -oE 'href="[0-9]+\.[0-9]+/"' | grep -oE '[0-9]+\.[0-9]+' | sort -V | tail -n1 || true)
        if [ -z "$ROCM_VER" ]; then
            print_error "无法探测最新版本 (网络受限?)"
            return 1
        fi
        print_success "最新版本: $ROCM_VER"
    else
        ROCM_VER="$ROCM_VERSION"
        print_info "使用 ROCm 版本: $ROCM_VER（本 fork 在 ${DEFAULT_ROCM_VERSION} 验证过；gfx1103 在更新版 MIGraphX 支持列表中被移除）"
    fi

    local base="https://repo.radeon.com/amdgpu-install/${ROCM_VER}/ubuntu/${CODENAME}/"
    local dpage
    if command -v curl >/dev/null 2>&1; then
        dpage=$(curl -fsSL --max-time 30 "$base" 2>/dev/null || true)
    else
        dpage=$(wget -qO- --timeout=30 "$base" 2>/dev/null || true)
    fi
    DEB_NAME=$(echo "$dpage" | grep -oE 'amdgpu-install_[^"]+_all\.deb' | head -n1 || true)
    if [ -z "$DEB_NAME" ]; then
        print_error "该版本在 ${CODENAME} 下没有 amdgpu-install 包（可试 --rocm-version latest）"
        return 1
    fi
    DEB_URL="${base}${DEB_NAME}"
    print_info "安装包: $DEB_URL"
    return 0
}

# ---------------- 安装 amdgpu-install（不装驱动本体） ----------------
# amdgpu-install 决定 apt 用哪一套 ROCm 源。机器上若已存在别的版本（比如之前装过 7.2.x），
# 只下载目标版本的 deb 却不替换它，--rocm-version 就形同虚设：最后装进来的仍是旧源里的版本。
# 注意 deb 文件名与包内版本号不是一回事（amdgpu-install_7.1.1.70101-1_all.deb 的包内
# Version 实际是 30.20.1.0.30200100-...），所以判断依据是「当前生效的 ROCm apt 源版本」。
amdgpu_install_pkg_version() {
    dpkg-query -W -f='${Version}' amdgpu-install 2>/dev/null || true
}

# 当前生效的 ROCm apt 源版本（形如 7.1.1）；没配源时输出空（兼容老 .list 与新 deb822 .sources）
rocm_source_version() {
    local f
    for f in /etc/apt/sources.list.d/rocm*.list /etc/apt/sources.list.d/rocm*.sources; do
        [ -f "$f" ] || continue
        # 排除 dpkg 备份（rocm.list.save 不是生效源，先命中会误判）
        case "$f" in *.save|*.dpkg-old|*.dpkg-dist) continue ;; esac
        grep -oE '/rocm/apt/[0-9]+\.[0-9]+\.[0-9]+' "$f" 2>/dev/null | head -1 | awk -F/ '{print $NF}'
        return 0
    done
}

# 描述“是否存在可用的 ROCm 包源”，兼容两种仓库布局：
#   老布局: /etc/apt/sources.list.d/rocm*.list     → repo.radeon.com/rocm/apt/<rocm版本>
#   新布局: /etc/apt/sources.list.d/amdgpu*.list   → repo.radeon.com/amdgpu/<栈版本>/ubuntu
# 输出形如 "rocm 7.2.2 (/etc/apt/sources.list.d/rocm.list)" 或 "amdgpu 30.20.1 (...)"；无源时输出空。
# 注意：栈版本（30.20.1）不是 ROCm 版本，不能拿去和 ROCM_VER 比较，所以单独提供本函数。
rocm_source_desc() {
    local f ver
    for f in /etc/apt/sources.list.d/rocm*.list /etc/apt/sources.list.d/rocm*.sources; do
        [ -f "$f" ] || continue
        case "$f" in *.save|*.dpkg-old|*.dpkg-dist) continue ;; esac
        ver=$(grep -oE '/rocm/apt/[0-9]+\.[0-9]+\.[0-9]+' "$f" 2>/dev/null | head -1 | awk -F/ '{print $NF}')
        if [ -n "$ver" ]; then
            echo "rocm $ver ($f)"
            return 0
        fi
    done
    for f in /etc/apt/sources.list.d/amdgpu*.list /etc/apt/sources.list.d/amdgpu*.sources; do
        [ -f "$f" ] || continue
        case "$f" in *.save|*.dpkg-old|*.dpkg-dist) continue ;; esac
        ver=$(sed -nE 's#.*/amdgpu/([0-9]+\.[0-9]+\.[0-9]+)/ubuntu.*#\1#p' "$f" 2>/dev/null | head -1)
        if [ -n "$ver" ]; then
            echo "amdgpu $ver ($f)"
            return 0
        fi
    done
}

# 已存在的 /etc/apt/sources.list.d/rocm*.list 若指向别的 ROCm 版本，
# 现在不再删除（删除会让机器彻底没有 ROCm 源 —— amdgpu 源里没有 migraphx 等包），
# 只提示；随后由 ensure_rocm_repo_for() 按目标版本重写。
clear_stale_rocm_sources() {
    local f repover
    for f in /etc/apt/sources.list.d/rocm*.list /etc/apt/sources.list.d/rocm*.sources; do
        [ -f "$f" ] || continue
        case "$f" in *.save|*.dpkg-old|*.dpkg-dist) continue ;; esac
        repover=$(grep -oE '/rocm/apt/[0-9]+\.[0-9]+\.[0-9]+' "$f" 2>/dev/null | head -1 | awk -F/ '{print $NF}')
        if [ -n "$repover" ] && [ "$repover" != "$ROCM_VER" ]; then
            print_warning "apt 源指向 ROCm $repover（目标 $ROCM_VER）: $f → 稍后会重写为目标版本"
        fi
    done
    return 0
}

# 确保 /etc/apt/sources.list.d/rocm.list 指向目标 ROCm 版本。
# 只有 rocm/apt/<ver> 源里有 migraphx；amdgpu/<栈>/ubuntu 只有驱动/安装器。
# 官方 amdgpu-install deb 自带公钥 /etc/apt/keyrings/rocm.gpg，这里直接复用。
ensure_rocm_repo_for() {
    local ver="$1" key=""
    if [ -z "$ver" ] || [ "$ver" = "latest" ]; then
        print_error "ensure_rocm_repo_for: 需要具体 ROCm 版本（收到 '${ver:-空}'）"
        return 1
    fi
    for key in /etc/apt/keyrings/rocm.gpg /usr/share/keyrings/rocm.gpg; do
        [ -f "$key" ] && break
    done
    if [ ! -f "$key" ]; then
        print_error "找不到 ROCm 仓库公钥（/etc/apt/keyrings/rocm.gpg）"
        print_error "请先安装对应版本的 amdgpu-install 包（它会写入公钥与源）:"
        print_error "  https://repo.radeon.com/amdgpu-install/$ver/ubuntu/$CODENAME/"
        return 1
    fi
    if [ "$(rocm_source_version)" = "$ver" ]; then
        print_success "ROCm $ver apt 源已就绪"
        return 0
    fi
    print_info "写入 ROCm $ver apt 源 → /etc/apt/sources.list.d/rocm.list"
    printf 'deb [arch=amd64 signed-by=%s] https://repo.radeon.com/rocm/apt/%s %s main\n' \
        "$key" "$ver" "$CODENAME" | $SUDO tee /etc/apt/sources.list.d/rocm.list >/dev/null || {
        print_error "写入 rocm.list 失败"
        return 1
    }
    print_success "已写入 rocm.list（ROCm $ver）"
    return 0
}

ensure_amdgpu_install() {
    local src want have deb_file="/tmp/amdgpu-install.deb"
    src=$(rocm_source_version)
    have=$(amdgpu_install_pkg_version)
    if command -v amdgpu-install >/dev/null 2>&1 && [ "$src" = "$ROCM_VER" ]; then
        print_success "amdgpu-install 已就绪（ROCm apt 源已是 $src）"
        return 0
    fi
    if [ -n "$src" ]; then
        print_warning "当前 ROCm apt 源是 $src，目标 $ROCM_VER → 重装 amdgpu-install 以切换源"
        print_warning "不重装的话，--rocm-version 只影响下载地址，实际装的仍是 $src 那套包。"
    fi
    print_info "下载 amdgpu-install（目标 ROCm $ROCM_VER）: $DEB_URL"
    rm -f "$deb_file"
    if command -v curl >/dev/null 2>&1; then
        curl -fSL --max-time 300 -o "$deb_file" "$DEB_URL" || return 1
    else
        wget -q -O "$deb_file" "$DEB_URL" || return 1
    fi
    # 从 deb 控制段读真实包版本（文件名不可信），用于判断是否需要重装/降级
    want=$(dpkg-deb -f "$deb_file" Version 2>/dev/null || true)
    if [ -n "$want" ] && [ "$have" = "$want" ]; then
        print_success "amdgpu-install 包版本已是 $have，只需清理旧源"
        clear_stale_rocm_sources
        return 0
    fi
    $SUDO apt-get install -y rsync >/dev/null 2>&1 || true
    # --allow-downgrades: 从更新版本（如 30.30.x）降回目标版本时必须给
    if ! $SUDO apt-get install -y --allow-downgrades "$deb_file" >/dev/null 2>&1; then
        $SUDO dpkg -i "$deb_file" >/dev/null 2>&1 || true
        $SUDO apt-get install -y --allow-downgrades -f >/dev/null 2>&1 || { print_error "依赖修复失败"; return 1; }
    fi
    # 装完必须回读校验：dpkg 拒绝降级时 apt 也可能"成功"退出，不校验就会一路错到底
    have=$(amdgpu_install_pkg_version)
    if [ -n "$want" ] && [ "$have" != "$want" ]; then
        print_error "amdgpu-install 仍不是目标版本（当前: ${have:-无}，目标: $want）"
        print_error "手动处理: sudo apt-get install -y --allow-downgrades $deb_file"
        return 1
    fi
    clear_stale_rocm_sources
    print_success "amdgpu-install 已就绪: ${have:-?}"
    return 0
}

# 机器上已装 ROCm 但版本与目标不一致时，仅标记需要卸载（实际卸载延后到用户确认之后）。
# apt 不会自动降级 20GB 的全栈，硬装只会得到两套混杂的 /opt/rocm-*，比不装更难收拾。
ROCM_NEED_UNINSTALL=0
detect_rocm_version_conflict() {
    local want="$1" have3
    ROCM_NEED_UNINSTALL=0
    [ "$want" = "latest" ] && return 0
    detect_rocm || return 0
    have3=$(printf '%s' "${ROCM_VER:-}" | grep -oE '^[0-9]+\.[0-9]+\.[0-9]+' || true)
    [ -n "$have3" ] || return 0
    if [ "$have3" = "$want" ]; then
        print_success "已装 ROCm $have3 与目标一致"
        return 0
    fi
    print_warning "已装 ROCm ${have3}（$ROCM_DIR）≠ 目标 ${want} → 需卸载旧版后重装"
    ROCM_NEED_UNINSTALL=1
    return 0
}

# amdgpu-install 30.x 起不再提供 amdgpu-uninstall 脚本，改用 amdgpu-install --uninstall
rocm_uninstall_cmd() {
    if command -v amdgpu-uninstall >/dev/null 2>&1; then
        echo "amdgpu-uninstall"
    elif command -v amdgpu-install >/dev/null 2>&1; then
        echo "amdgpu-install --uninstall"
    fi
}

# 实际执行卸载（在用户确认 / dry-run 检查之后调用）
# 卸载失败必须中止：继续装另一版本会留下两套混杂的 /opt/rocm-*
do_rocm_uninstall_if_needed() {
    local cmd
    [ "${ROCM_NEED_UNINSTALL:-0}" = "1" ] || return 0
    cmd=$(rocm_uninstall_cmd)
    if [ -z "$cmd" ]; then
        print_error "找不到卸载工具（amdgpu-uninstall 与 amdgpu-install --uninstall 均不可用）"
        print_error "手动卸载后重试: sudo apt-get purge 'rocm*' 或先装 amdgpu-install 再执行 --uninstall"
        return 1
    fi
    print_info "卸载旧版 ROCm（$cmd -y）..."
    # shellcheck disable=SC2086
    if ! $SUDO $cmd -y; then
        print_error "卸载失败 —— 继续安装不同版本会留下两套混杂的 /opt/rocm-*，已中止"
        print_error "手动卸载: sudo $cmd -y"
        return 1
    fi
    ROCM_NEED_UNINSTALL=0
    # 回读校验：残留 /opt/rocm-* 会让后续 amdgpu-install 装成旧版本
    if detect_rocm; then
        print_error "卸载后仍检测到 ROCm ${ROCM_VER:-?}（$ROCM_DIR）"
        print_error "请手动清理残留后重试: sudo rm -rf /opt/rocm /opt/rocm-*"
        return 1
    fi
    print_success "旧版 ROCm 已卸载"
    return 0
}

# ---------------- 磁盘余量检查 ----------------
# ROCm 全栈装完占磁盘约 20 GB（本机实测 /opt/rocm-7.1.1 = 19G），另外 apt 下载缓存还要临时空间。
# 装到一半空间不足会留下半个 ROCm，比直接不装更难收拾 —— 所以这里不足就明确拒绝。
check_disk_space() {
    local need_gb="$1" avail_gb
    avail_gb=$(df -BG --output=avail /opt 2>/dev/null | tail -1 | tr -dc '0-9' || true)
    if [ -z "$avail_gb" ]; then
        print_warning "无法探测 /opt 可用空间，跳过磁盘检查。"
        return 0
    fi
    if [ "$avail_gb" -lt "$need_gb" ]; then
        print_error "磁盘空间不足: /opt 可用 ${avail_gb} GB，至少需要 ${need_gb} GB（ROCm 装完约 20 GB）。"
        print_error "先清理空间再重跑本脚本。"
        return 1
    fi
    print_info "磁盘余量: /opt 可用 ${avail_gb} GB（ROCm 约需 ${need_gb} GB）"
    return 0
}

# ---------------- 路线 A: 只装 OpenCL ----------------
install_opencl_only() {
    print_info "步骤 1/4: 准备 amdgpu-install..."
    get_latest_rocm || return 1
    ensure_amdgpu_install || return 1

    print_info "步骤 2/4: 更新软件源..."
    wait_for_apt_lock || return 1
    ensure_dpkg_consistent || return 1
    $SUDO apt-get update >/dev/null 2>&1 || { print_error "apt update 失败, 请检查网络/源"; return 1; }

    print_info "步骤 3/4: 安装 OpenCL 运行时 (amdgpu-install --usecase=opencl --no-dkms)..."
    print_info "--no-dkms: 沿用系统内核自带的 amdgpu 驱动，不装 DKMS 模块（避免黑屏风险）"
    if [ "$DRY_RUN" = "1" ]; then
        print_info "[dry-run] 将执行: $SUDO amdgpu-install -y --usecase=opencl --no-dkms"
        print_info "[dry-run] 随后: 修复 OpenCL ICD 路径 + 添加 video/render 组"
        return 0
    fi
    wait_for_apt_lock || return 1
    if command -v amdgpu-install >/dev/null 2>&1; then
        $SUDO amdgpu-install -y --usecase=opencl --no-dkms || {
            print_warning "amdgpu-install 方式失败, 尝试直接安装 rocm-opencl-runtime..."
            $SUDO apt-get install -y --allow-downgrades rocm-opencl-runtime || return 1
        }
    else
        $SUDO apt-get install -y --allow-downgrades rocm-opencl-runtime || return 1
    fi

    print_info "步骤 4/4: 修复 OpenCL ICD 路径 (新版 ROCm 兼容)..."
    fix_icd_links
    add_user_groups
    return 0
}

# ---------------- 路线 B: ROCm 全栈 + MIGraphX ----------------
install_rocm_migraphx() {
    local target="$ROCM_VERSION" have3="" rocm_already=0
    if detect_rocm; then
        have3=$(printf '%s' "${ROCM_VER:-}" | grep -oE '^[0-9]+\.[0-9]+\.[0-9]+' || true)
    fi
    # 全栈已在位（版本一致）时只补 migraphx 包：省掉几 GB 下载，也避免 amdgpu-install 顺手改动已装版本
    if [ -n "$have3" ] && [ "$have3" = "$target" ]; then
        rocm_already=1
        print_info "ROCm $have3 全栈已在位（$ROCM_DIR）→ 只补 migraphx 包，跳过全栈安装"
        local src desc
        src=$(rocm_source_version)
        desc=$(rocm_source_desc)
        if [ -z "$desc" ]; then
            print_warning "没找到 ROCm/migraphx 的 apt 源（rocm*.list 与 amdgpu*.list 都没有）—— migraphx 包可能装不上"
            print_warning "若步骤 4 失败，先补源: sudo amdgpu-install --usecase=rocm --no-dkms，或手动加 repo.radeon.com/rocm/apt/$target"
        elif [ -n "$src" ] && [ "$src" != "$target" ]; then
            print_warning "apt 源指向 ROCm $src，与已装 $target 不一致 → 可能装进错版本的 migraphx"
        else
            print_info "apt 源: $desc"
        fi
    else
        print_warning "即将安装 ROCm 全栈 + MIGraphX（下载数 GB；装完占磁盘约 20 GB，本机实测 /opt/rocm-7.1.1 = 19G）"
        print_warning "视网络状况需要十几分钟到半小时以上。"
    fi
    # 磁盘检查放在最前：装到一半空间不足会留下半个 ROCm，比不装更难收拾（只补 migraphx 需求小得多）
    if [ "$rocm_already" = "1" ]; then
        check_disk_space 5 || return 1
    else
        check_disk_space 25 || return 1
    fi
    # 已装版本与目标不一致就标记卸载（实际卸载延后到确认之后）
    detect_rocm_version_conflict "$target" || return 1
    # dry-run 放在确认之前：只看计划时不打断、也不需要按 y
    if [ "$DRY_RUN" = "1" ]; then
        if [ "$rocm_already" = "1" ]; then
            print_info "[dry-run] ROCm $have3 已在位，将跳过 amdgpu-install"
        else
            print_info "[dry-run] 将执行: $SUDO amdgpu-install -y --usecase=rocm --no-dkms"
        fi
        if [ "${ROCM_NEED_UNINSTALL:-0}" = "1" ]; then
            print_info "[dry-run] 将执行: $SUDO $(rocm_uninstall_cmd) -y（卸载旧版）"
        fi
        print_info "[dry-run] 随后: $SUDO apt-get install -y migraphx + 修复 ICD + 用户组"
        return 0
    fi
    if [ "$ASSUME_YES" != "1" ]; then
        read -r -p "确认继续? (y/N): " -n 1
        echo
        [[ $REPLY =~ ^[Yy]$ ]] || { echo "已取消。"; return 1; }
    fi
    # 用户已确认（或 -y）后才做破坏性/耗时操作
    wait_for_apt_lock || return 1
    ensure_dpkg_consistent || return 1
    # 卸载失败必须中止
    do_rocm_uninstall_if_needed || return 1

    # DKMS 残留会让内核自带的 amdgpu 驱动被顶掉（只提示，不卸载）
    if detect_dkms_residue; then
        print_warning "检测到 DKMS 残留: $DKMS_RESIDUE"
        print_warning "--no-dkms 只保证本次不装新 DKMS，残留的仍会优先于内核自带驱动加载。"
        print_warning "如需回到内核自带驱动: sudo apt-get remove --purge amdgpu-dkms rock-dkms 后重启。"
    fi

    print_info "步骤 1/5: 准备 amdgpu-install..."
    if [ "$rocm_already" = "1" ]; then
        print_success "跳过（已装 ROCm $have3，不需要 amdgpu-install）"
    else
        get_latest_rocm || return 1
        ensure_amdgpu_install || return 1
    fi

    print_info "步骤 2/5: 更新软件源..."
    wait_for_apt_lock || return 1
    $SUDO apt-get update >/dev/null 2>&1 || { print_error "apt update 失败"; return 1; }

    print_info "步骤 3/5: 安装 ROCm 全栈 (amdgpu-install --usecase=rocm --no-dkms)..."
    if [ "$rocm_already" = "1" ]; then
        print_info "跳过：ROCm $have3 已在位（避免重复下载与版本混杂）"
    else
        wait_for_apt_lock || return 1
        print_info "--no-dkms: 沿用系统内核自带的 amdgpu 驱动，不装 DKMS 模块（避免黑屏风险）"
        $SUDO amdgpu-install -y --usecase=rocm --no-dkms || { print_error "ROCm 安装失败"; return 1; }
    fi

    print_info "步骤 4/5: 安装 migraphx 包..."
    wait_for_apt_lock || return 1
    ensure_dpkg_consistent || return 1
    # migraphx 只在 rocm/apt/<ver> 里；amdgpu/<栈> 源没有这个包
    ensure_rocm_repo_for "$target" || return 1
    $SUDO apt-get update >/dev/null 2>&1 || { print_error "apt update 失败（ROCm $target 源不可用）"; return 1; }
    # 必须用 C locale：中文环境下 apt-cache 输出 "候选：" 而非 "Candidate:"，
    # 直接匹配会误判成"没有候选版本"
    local cand pol
    pol=$($SUDO env LC_ALL=C apt-cache policy migraphx 2>&1 || true)
    cand=$(printf '%s\n' "$pol" | awk '/^ *Candidate:/{print $2; exit}')
    if [ -z "$cand" ] || [ "$cand" = "(none)" ]; then
        print_error "ROCm $target 源里没有 migraphx 候选版本"
        print_error "rocm.list 内容:"
        $SUDO cat /etc/apt/sources.list.d/rocm.list 2>/dev/null | sed 's/^/    /'
        print_error "apt-cache policy migraphx:"
        printf '%s\n' "$pol" | sed 's/^/    /'
        return 1
    fi
    print_info "migraphx 候选版本: $cand"
    if ! $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y migraphx; then
        print_error "migraphx 安装失败"
        return 1
    fi

    print_info "步骤 5/5: 修复 OpenCL ICD + 用户组..."
    fix_icd_links
    add_user_groups

    if detect_migraphx; then
        print_success "MIGraphX 可用: $MGX_VER"
    else
        print_error "migraphx 装完仍无法 import —— 确认: /usr/bin/python3 -c 'import migraphx'"
        return 1
    fi
    return 0
}

add_user_groups() {
    # sudo 执行时 $USER 是 root —— 必须用 SUDO_USER 回溯真实登录用户，否则组加到 root 身上
    local target_user="${SUDO_USER:-${USER:-$(whoami)}}"
    $SUDO usermod -a -G video,render "$target_user" 2>/dev/null || {
        print_warning "无法自动添加用户组, 请手动执行: sudo usermod -a -G video,render $target_user"
        return 0
    }
    print_success "已把 $target_user 加入 video/render 组 (重新登录后生效)"
}

# ---------------- 后续提示 ----------------
print_next_steps() {
    echo ""
    print_info "==================== 下一步 ===================="
    if detect_migraphx; then
        echo "  路线 B（MIGraphX）已就绪："
        echo "    cd <openpilot 仓库> && scons -u -j\$(nproc)    # 自动编 .mxr（大模型 3 分钟左右）"
        echo "    启动前确认 venv 能 import migraphx（本脚本 --openpilot-dir 可自动配）"
        echo "    运行时会自动优先 .mxr；产物缺失才会回退 tinygrad pkl"
    else
        echo "  路线 A（CL）已就绪："
        echo "    cd <openpilot 仓库> && scons -u -j\$(nproc)    # 自动编 tinygrad pkl"
        echo "    当前是 --cl-only（或 ROCm 没装成功）；装 MIGraphX: sudo $0 -y  # 默认就会装"
    fi
    echo "  重新登录一次使 video/render 组生效；之后 clinfo -l 应能看到设备。"
    if detect_dkms_residue; then
        print_warning "检测到 DKMS 残留: $DKMS_RESIDUE"
        print_warning "它可能顶掉内核自带的 amdgpu 驱动；处理方式（本脚本不自动做）:"
        echo "    sudo apt-get remove --purge amdgpu-dkms rock-dkms && sudo reboot"
    fi
    echo ""
}

# ---------------- 主流程 ----------------
main() {
    local need_install_cl=0

    check_ubuntu || exit 1
    # auto（默认）→ 已装什么就用什么；显式 --rocm-version 时保持用户指定
    resolve_rocm_version

    if [ "$CHECK_ONLY" = "1" ]; then
        install_clinfo
        report_env
        print_next_steps
        exit 0
    fi

    check_root || exit 1
    check_tools || exit 1

    install_clinfo
    if check_opencl; then
        print_success "OpenCL 已可用，无需安装。"
    else
        need_install_cl=1
    fi

    # 仅体检结论
    if [ "$need_install_cl" = "0" ] && [ "$WITH_ROCM" = "0" ]; then
        report_env
        [ -n "$OPENPILOT_DIR" ] && configure_openpilot_venv "$OPENPILOT_DIR"
        report_env
        print_next_steps
        exit 0
    fi

    if [ "$need_install_cl" = "1" ]; then
        print_warning "未检测到 OpenCL 平台。"
        if [ "$ASSUME_YES" != "1" ]; then
            read -r -p "是否安装 OpenCL 运行时 (自动探测最新版 ROCm)? (y/N): " -n 1
            echo
            if [[ ! $REPLY =~ ^[Yy]$ ]]; then
                echo "用户取消安装。"
                exit 0
            fi
        fi
        print_info "===== 安装 OpenCL 运行时 ====="
        install_opencl_only || { print_error "OpenCL 安装失败"; exit 1; }
    fi

    if [ "$WITH_ROCM" = "1" ]; then
        # 版本也要匹配才跳过：旧版 migraphx 虽能 import，但可能缺 parse_onnx 等新 API
        local have3
        have3=$(printf '%s' "${ROCM_VER:-}" | grep -oE '^[0-9]+\.[0-9]+\.[0-9]+' || true)
        if detect_migraphx && [ "$have3" = "$ROCM_VERSION" ]; then
            print_success "MIGraphX 已可用（$MGX_VER），版本匹配 $ROCM_VERSION，跳过 ROCm 安装。"
        else
            if detect_migraphx; then
                print_warning "MIGraphX 可 import 但 ROCm 版本 $have3 ≠ 目标 $ROCM_VERSION → 仍要升级"
            fi
            print_info "===== 安装 ROCm 全栈 + MIGraphX ====="
            install_rocm_migraphx || { print_error "ROCm/MIGraphX 安装失败"; exit 1; }
        fi
    fi

    # 编 .mxr 用的是系统 python（不是 venv），缺 numpy/onnx 会让 scons 整体失败
    if detect_migraphx; then
        print_info "===== 检查系统 python 编译依赖（编 .mxr 用）====="
        ensure_python_build_deps || \
            print_warning "编译依赖未补齐 —— scons 编 .mxr 会失败，按上面提示手动处理后重跑。"
    fi

    if [ -n "$OPENPILOT_DIR" ]; then
        print_info "===== 配置 openpilot venv ====="
        configure_openpilot_venv "$OPENPILOT_DIR"
    fi

    report_env
    print_next_steps
}

main "$@"
