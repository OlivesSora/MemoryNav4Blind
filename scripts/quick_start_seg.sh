#!/usr/bin/env bash
# Start the hardware gateway, device client, GPS, and MemoryNav in tmux.
set -Eeuo pipefail

DEVICE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
SERVER_DIR="${SERVER_DIR:-$(dirname -- "$DEVICE_DIR")/blind-nav-server}"
CONDA_SH="${CONDA_SH:-$HOME/anaconda3/etc/profile.d/conda.sh}"
SESSION_NAME="${SESSION_NAME:-memory-nav-seg}"
HARDWARE_READY_TIMEOUT="${HARDWARE_READY_TIMEOUT:-180}"

usage() {
    cat <<'EOF'
用法：
  bash memory_nav/scripts/quick_start_seg.sh --route-id ID [--config FILE] [--attach]

--config 的相对路径以 blind-nav 项目根目录为基准。
默认在后台启动 tmux 会话 memory-nav-seg；--attach 会在启动后进入会话。

环境变量：
  SESSION_NAME             tmux 会话名（默认：memory-nav-seg）
  SERVER_DIR               硬件网关项目目录
  CONDA_SH                 conda.sh 文件路径
  HARDWARE_READY_TIMEOUT   等待网关端口及设备连接各阶段的秒数（默认：180）
EOF
}

route_id=""
config="memory_nav/config/memory_nav.yaml"
attach=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --route-id|--config)
            if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
                echo "$1 需要一个值" >&2
                exit 2
            fi
            if [[ "$1" == --route-id ]]; then
                route_id="$2"
            else
                config="$2"
            fi
            shift 2
            ;;
        --attach) attach=true; shift ;;
        --help|-h) usage; exit 0 ;;
        *) echo "未知参数：$1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -z "$route_id" ]]; then
    echo "--route-id 为必填参数" >&2
    usage >&2
    exit 2
fi
if [[ "$config" != /* ]]; then
    config="$DEVICE_DIR/$config"
fi
if [[ ! -f "$config" ]]; then
    echo "配置文件不存在：$config" >&2
    exit 1
fi
if [[ ! -d "$SERVER_DIR" ]]; then
    echo "硬件网关目录不存在：$SERVER_DIR" >&2
    exit 1
fi
SERVER_DIR="$(cd -- "$SERVER_DIR" && pwd)"
[[ -f "$CONDA_SH" ]] || { echo "找不到 conda.sh：$CONDA_SH" >&2; exit 1; }
CONDA_SH="$(realpath -- "$CONDA_SH")"
if ! [[ "$HARDWARE_READY_TIMEOUT" =~ ^[1-9][0-9]*$ ]]; then
    echo "HARDWARE_READY_TIMEOUT 必须是正整数" >&2
    exit 2
fi
for command in adb tmux python3; do
    if ! command -v "$command" >/dev/null 2>&1; then
        echo "缺少命令：$command" >&2
        exit 1
    fi
done
if tmux has-session -t "=$SESSION_NAME" 2>/dev/null; then
    echo "tmux 会话已存在：$SESSION_NAME（tmux attach -t $SESSION_NAME）" >&2
    exit 1
fi

printf -v activate 'source %q && conda activate blind && ' "$CONDA_SH"
cd -- "$DEVICE_DIR"
bash -c "${activate}exec python3 - \"\$@\"" _ "$route_id" "$config" <<'PY'
import sys
from pathlib import Path

from memory_nav.config import load_config
from memory_nav.recording.session_writer import validate_route_id
from memory_nav.replay.replay_nav import validate_ready_route

try:
    route_dir = Path(load_config(sys.argv[2])["routes_dir"]) / validate_route_id(sys.argv[1])
    validate_ready_route(route_dir)
except (OSError, ValueError) as error:
    sys.exit(f"无法跟随路线 {sys.argv[1]}：{error}")
PY

echo "检查 Rokid ADB 连接…"
adb start-server >/dev/null
device_serial="$(adb devices | awk '$2 == "device" {print $1; exit}')"
if [[ -z "$device_serial" ]]; then
    echo "未发现已授权的 Rokid 设备，请先连接并授权 USB 调试。" >&2
    exit 1
fi
adb -s "$device_serial" reverse tcp:9989 tcp:9989

gateway_pane="$(tmux new-session -d -P -F '#{pane_id}' -s "$SESSION_NAME" -n navigation \
    -c "$SERVER_DIR" bash -c "${activate}exec python3 -m src.hardware_gateway")"
trap 'tmux kill-session -t "=$SESSION_NAME" 2>/dev/null || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
gps_pane="$(tmux split-window -d -P -F '#{pane_id}' -h -t "$gateway_pane" -c "$DEVICE_DIR" \
    bash -c "${activate}exec python3 utils/gps_server.py")"
device_pane="$(tmux split-window -d -P -F '#{pane_id}' -v -t "$gateway_pane" -c "$DEVICE_DIR" \
    'exec bash')"
nav_pane="$(tmux split-window -d -P -F '#{pane_id}' -v -t "$gps_pane" -c "$DEVICE_DIR" \
    'exec bash')"

tmux select-pane -t "$gateway_pane" -T '硬件网关'
tmux select-pane -t "$device_pane" -T '设备客户端（等待网关）'
tmux select-pane -t "$gps_pane" -T 'GPS 服务'
tmux select-pane -t "$nav_pane" -T '记忆导航（等待设备）'
tmux set-option -t "$SESSION_NAME:navigation" pane-border-status top
tmux set-option -t "$SESSION_NAME:navigation" pane-border-format ' #{pane_title} '
tmux set-option -t "$SESSION_NAME:navigation" remain-on-exit on

# 网关的 /health 要等设备接入后才可用，因此先检查 WebSocket 监听端口。
echo "等待硬件网关 WebSocket 端口 7002 就绪（最长 ${HARDWARE_READY_TIMEOUT} 秒）…"
deadline=$((SECONDS + HARDWARE_READY_TIMEOUT))
gateway_ready=false
while (( SECONDS < deadline )); do
    if python3 -c 'import socket; socket.create_connection(("127.0.0.1", 7002), timeout=0.5).close()' \
        >/dev/null 2>&1; then
        gateway_ready=true
        break
    fi
    if [[ "$(tmux display-message -p -t "$gateway_pane" '#{pane_dead}')" == 1 ]]; then
        tmux capture-pane -p -t "$gateway_pane" >&2
        break
    fi
    sleep 1
done
if [[ "$gateway_ready" != true ]]; then
    echo "硬件网关端口 7002 未就绪，请检查硬件网关窗格中的报错。" >&2
    exit 1
fi

tmux respawn-pane -k -t "$device_pane" -c "$DEVICE_DIR" bash -c "${activate}exec python3 client.py"
tmux select-pane -t "$device_pane" -T '设备客户端'

echo "等待硬件网关与设备客户端连接（最长 ${HARDWARE_READY_TIMEOUT} 秒）…"
deadline=$((SECONDS + HARDWARE_READY_TIMEOUT))
connected=false
while (( SECONDS < deadline )); do
    if python3 -c '
import json
from urllib.request import urlopen
payload = json.load(urlopen("http://127.0.0.1:7001/health", timeout=2))
raise SystemExit(0 if payload.get("hardware_connected") else 1)
' >/dev/null 2>&1; then
        connected=true
        break
    fi
    if [[ "$(tmux display-message -p -t "$device_pane" '#{pane_dead}')" == 1 ]]; then
        tmux capture-pane -p -t "$device_pane" >&2
        break
    fi
    sleep 1
done
if [[ "$connected" != true ]]; then
    echo "设备连接超时，请检查硬件网关和设备客户端。" >&2
    exit 1
fi

if ! python3 -c '
import json
from urllib.request import urlopen
payload = json.load(urlopen("http://127.0.0.1:9000/gps", timeout=2))
raise SystemExit(0 if payload.get("gps_data") else 1)
' >/dev/null 2>&1; then
    echo "警告：GPS 服务暂无有效定位；请连接手机定位或检查 RTK，导航会提示停止前进。" >&2
fi

printf -v nav_command 'export BLIND_NAV_PROJECT_DIR=%q && exec bash %q --route-id %q --config %q --seg-backend tensorrt --seg-device cuda' \
    "$SERVER_DIR" "$DEVICE_DIR/memory_nav/scripts/follow_reference_trajectory_seg.sh" "$route_id" "$config"
tmux respawn-pane -k -t "$nav_pane" -c "$DEVICE_DIR" bash -c "${activate}${nav_command}"
tmux select-pane -t "$nav_pane" -T '记忆导航'
tmux select-pane -t "$nav_pane"
trap - EXIT INT TERM

echo "启动完成：tmux 会话 '$SESSION_NAME'。"
echo "进入会话：tmux attach -t $SESSION_NAME"
echo "停止服务：tmux kill-session -t $SESSION_NAME"
if [[ "$attach" == true ]]; then
    exec tmux attach -t "=$SESSION_NAME"
fi
