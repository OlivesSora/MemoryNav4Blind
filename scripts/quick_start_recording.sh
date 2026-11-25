#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
CONDA_SH="${CONDA_SH:-$HOME/anaconda3/etc/profile.d/conda.sh}"
SESSION_NAME="${SESSION_NAME:-memory-nav-record}"
GPS_READY_TIMEOUT="${GPS_READY_TIMEOUT:-180}"

export NO_PROXY="${NO_PROXY:+$NO_PROXY,}localhost,127.0.0.1,::1"
export no_proxy="${no_proxy:+$no_proxy,}localhost,127.0.0.1,::1"

usage() {
    cat <<'HELP'
用法：
  bash memory_nav/scripts/quick_start_recording.sh --route-id ID [--config FILE] [--camera] [--attach]

启动 GPS 服务，录制 GPS、IMU 和 Rokid 连续图像。按 Ctrl+C 后自动构建参考路线。
--attach 启动后进入 tmux 会话。
--config 的相对路径以 blind-nav 项目根目录为基准。

环境变量：SESSION_NAME（默认 memory-nav-record）、CONDA_SH、GPS_READY_TIMEOUT（默认 180 秒）。
HELP
}

route_id=""
config=""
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
        --camera) shift ;;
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
if ! [[ "$GPS_READY_TIMEOUT" =~ ^[1-9][0-9]*$ ]]; then
    echo "GPS_READY_TIMEOUT 必须为正整数" >&2
    exit 2
fi
command -v tmux >/dev/null || { echo "缺少命令：tmux" >&2; exit 1; }
command -v python3 >/dev/null || { echo "缺少命令：python3" >&2; exit 1; }
[[ -f "$CONDA_SH" ]] || { echo "找不到 conda.sh：$CONDA_SH" >&2; exit 1; }
CONDA_SH="$(realpath -- "$CONDA_SH")"
if tmux has-session -t "=$SESSION_NAME" 2>/dev/null; then
    echo "tmux 会话已存在：$SESSION_NAME" >&2
    exit 1
fi

printf -v activate 'source %q && conda activate blind && ' "$CONDA_SH"
cd -- "$PROJECT_ROOT"
config_args=()
if [[ -n "$config" ]]; then
    config_args=(--config "$config")
fi
route_dir="$(bash -c "${activate}exec python3 - \"\$@\"" _ "$route_id" "$config" <<'PY'
import sys
from pathlib import Path

from memory_nav.config import load_config
from memory_nav.recording.session_writer import validate_route_id

try:
    route_dir = Path(load_config(sys.argv[2] or None)["routes_dir"]) / validate_route_id(sys.argv[1])
    if route_dir.exists():
        raise ValueError(f"路线已存在，请换一个路线 ID：{route_dir}")
except ValueError as error:
    sys.exit(str(error))
print(route_dir)
PY
)"

command -v adb >/dev/null || { echo "缺少命令：adb" >&2; exit 1; }
adb start-server >/dev/null
adb reverse tcp:9989 tcp:9989

gps_pane="$(tmux new-session -d -P -F '#{pane_id}' -s "$SESSION_NAME" -n recording \
    -e "NO_PROXY=$NO_PROXY" -e "no_proxy=$no_proxy" \
    -c "$PROJECT_ROOT" bash -c "${activate}exec python3 utils/gps_server.py")"
trap 'tmux kill-session -t "=$SESSION_NAME" 2>/dev/null || true' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
record_pane="$(tmux split-window -d -P -F '#{pane_id}' -v -t "$gps_pane" -c "$PROJECT_ROOT" 'exec bash')"
tmux select-pane -t "$gps_pane" -T 'GPS 服务'
tmux select-pane -t "$record_pane" -T '路线录制'
tmux set-option -t "$SESSION_NAME:recording" pane-border-status top
tmux set-option -t "$SESSION_NAME:recording" pane-border-format ' #{pane_title} '
tmux set-option -t "$SESSION_NAME:recording" remain-on-exit on

echo "等待 GPS 定位（最长 ${GPS_READY_TIMEOUT} 秒）…"
deadline=$((SECONDS + GPS_READY_TIMEOUT))
while ! python3 -c '
import json
from urllib.request import urlopen

with urlopen("http://127.0.0.1:9000/gps", timeout=2) as response:
    raise SystemExit(not json.load(response).get("gps_data"))
' >/dev/null 2>&1; do
    if [[ "$(tmux display-message -p -t "$gps_pane" '#{pane_dead}')" == 1 ]]; then
        tmux capture-pane -p -t "$gps_pane" >&2
        echo "GPS 服务启动失败。" >&2
        exit 1
    fi
    if (( SECONDS >= deadline )); then
        echo "等待 GPS 定位超时，请检查 RTK 或手机定位。" >&2
        exit 1
    fi
    sleep 1
done

route_args=(--route-id "$route_id" "${config_args[@]}")
record_args=("${route_args[@]}" --camera --image-sequence)
printf -v record '%q ' bash "$SCRIPT_DIR/start_recording.sh" "${record_args[@]}"
printf -v build '%q ' bash "$SCRIPT_DIR/build_reference.sh" "${route_args[@]}"
printf -v check '%q ' python3 -c '
import sys
from pathlib import Path

from memory_nav.replay.replay_nav import validate_ready_route

route_dir = Path(sys.argv[1])
try:
    validate_ready_route(route_dir)
except (OSError, ValueError) as error:
    sys.exit(str(error))
' "$route_dir"
printf -v stop_gps '%q ' tmux kill-pane -t "$gps_pane"
printf -v mark_ready '%q ' tmux set-option -t "$SESSION_NAME" @memory_nav_record_ready 1
printf -v ready_message '%q ' printf '%s\n' "参考路线已就绪：$route_dir"

# Keep the wrapper alive when Ctrl+C stops the recorder, then build from flushed data.
tmux respawn-pane -k -t "$record_pane" -c "$PROJECT_ROOT" bash -c "
    stop_gps() { ${stop_gps} 2>/dev/null || true; }
    trap ':' INT
    trap stop_gps EXIT
    ${activate}${record} &&
        stop_gps &&
        trap - EXIT &&
        echo '录制已结束，正在生成参考路线…' &&
        ${build} && ${check} &&
        ${mark_ready} && ${ready_message}
"
tmux select-pane -t "$record_pane"
trap - EXIT INT TERM

echo "进入录制：tmux attach -t $SESSION_NAME"
if [[ "$attach" == true ]]; then
    tmux attach -t "=$SESSION_NAME"
    if [[ "$(tmux show-options -qv -t "$SESSION_NAME" @memory_nav_record_ready)" == 1 ]]; then
        tmux kill-session -t "=$SESSION_NAME"
    fi
fi
