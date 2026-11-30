"""Accept voice-intent route selections and start one memory-navigation task."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import ProxyHandler, Request, build_opener

from memory_nav.config import PROJECT_ROOT, load_config
from memory_nav.recording.session_writer import validate_route_id


class Dispatcher:
    def __init__(self, method, config, hfov, server_dir, lotis_dir, catalog):
        self.method, self.config, self.hfov = method, Path(config).resolve(), hfov
        self.server_dir, self.lotis_dir, self.catalog = Path(server_dir).resolve(), Path(lotis_dir).resolve(), Path(catalog).resolve()
        self.process = None
        self.lock = threading.Lock()
        load_config(self.config)
        if method == "lotis" and (not math.isfinite(hfov) or not 0 < hfov < 180):
            raise ValueError("--hfov-deg 必须大于 0 且小于 180")

    def resolve_path(self, data):
        path = data.get("path")
        if path is None and isinstance(data.get("route"), dict):
            path = data["route"].get("path")
        if path is None:
            # 兼容现有语音服务：它目前只发送固定格式的 question。
            question = data.get("question")
            match = re.fullmatch(r"我在(.+?)[，,]我想.+?前往(.+)", question.strip()) if isinstance(question, str) else None
            if not match:
                raise ValueError("请提供路线 path，或提供现有语音服务的出发地和目的地")
            origin, destination = (part.strip().casefold() for part in match.groups())
            routes = json.loads(self.catalog.read_text(encoding="utf-8"))["routes"]
            matches = [route for route in routes if str(route.get("start", "")).strip().casefold() == origin and str(route.get("end", "")).strip().casefold() == destination]
            if len(matches) != 1:
                raise ValueError(f"路线匹配失败（匹配到 {len(matches)} 条）：{origin} -> {destination}；请检查路线表")
            path = matches[0].get("path")
        if not isinstance(path, str) or not path.strip():
            raise ValueError("路线 path 必须是非空字符串")
        route = Path(path.strip()).expanduser()
        route = (route if route.is_absolute() else PROJECT_ROOT / route).resolve()
        if not route.is_dir():
            raise ValueError(f"路线目录不存在：{route}")
        return route

    @staticmethod
    def update_voice_status(active):
        request = Request("http://127.0.0.1:8011/", data=json.dumps({"is_navigating": active}).encode(), headers={"Content-Type": "application/json"}, method="POST")
        try:
            with build_opener(ProxyHandler({})).open(request, timeout=1) as response:
                response.read()
        except OSError as exc:
            print(f"无法同步语音服务导航状态：{exc}", flush=True)

    def watch(self, process):
        code = process.wait()
        with self.lock:
            if self.process is process:
                self.update_voice_status(False)
                print(f"记忆导航进程结束：pid={process.pid}，退出码={code}", flush=True)

    def start(self, data):
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                raise RuntimeError("已有记忆导航任务正在运行")
            route = self.resolve_path(data)
            analysis = PROJECT_ROOT / "memory_nav" / "analysis"
            analysis.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env["BLIND_NAV_PROJECT_DIR"] = str(self.server_dir)
            env["PYTHONUNBUFFERED"] = "1"
            if self.method == "gps_follower":
                from memory_nav.replay.replay_nav import validate_ready_route
                import yaml
                validate_route_id(route.name)
                validate_ready_route(route)
                config = load_config(self.config)
                config["routes_dir"] = str(route.parent)
                # Keep the config for the lifetime of the child and for diagnostics.
                run_dir = Path(tempfile.mkdtemp(prefix="intent-gps-", dir=analysis))
                run_config = run_dir / "config.yaml"
                run_config.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
                command = ["bash", str(PROJECT_ROOT / "memory_nav/scripts/follow_reference_trajectory_seg.sh"), "--route-id", route.name, "--config", str(run_config), "--seg-backend", "tensorrt", "--seg-device", "cuda", "--log-dir", str(run_dir)]
                cwd = PROJECT_ROOT
            else:
                images = route / "images"
                if not images.is_dir() or sum(1 for f in images.iterdir() if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}) < 2:
                    raise ValueError(f"LoTIS 路线至少需要两张图像：{images}")
                python = self.lotis_dir / ".venv/bin/python"
                if not python.is_file():
                    raise ValueError(f"LoTIS Python 不存在：{python}")
                run_name = f"intent-lotis-{datetime.now():%Y%m%d_%H%M%S}"
                run_dir = analysis / run_name
                suffix = 1
                while True:
                    try:
                        run_dir.mkdir()
                        break
                    except FileExistsError:
                        run_dir = analysis / f"{run_name}_{suffix}"
                        suffix += 1
                env["LOTIS_RUN_DIR"] = str(run_dir)
                env["PYTHONPATH"] = os.pathsep.join((str(PROJECT_ROOT), str(self.lotis_dir), env.get("PYTHONPATH", "")))
                command = [str(python), "-m", "memory_nav.replay.lotis_follow", str(self.config), "--trajectory", str(images), "--hfov-deg", str(self.hfov), "--live", "--blind-nav-server", str(self.server_dir)]
                cwd = self.lotis_dir
                command = [sys.executable, str(self.server_dir / "scripts/run_with_gps.py"), str(run_dir), *command]
            # LoTIS and CAT-Seg keep their usual separate logs; this captures launch errors too.
            with (run_dir / "dispatcher-child.log").open("ab", buffering=0) as output:
                self.process = subprocess.Popen(command, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
            self.update_voice_status(True)
            threading.Thread(target=self.watch, args=(self.process,), daemon=True).start()
            print(f"启动 {self.method}：{route}；pid={self.process.pid}；日志={run_dir}", flush=True)
            return {"ok": True, "path": str(route), "method": self.method, "pid": self.process.pid, "log_dir": str(run_dir)}

    def stop(self):
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                try:
                    os.killpg(self.process.pid, signal.SIGTERM)
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait()
                except ProcessLookupError:
                    pass
                self.update_voice_status(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("gps_follower", "lotis"), required=True)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "memory_nav/config/memory_nav.yaml"))
    parser.add_argument("--hfov-deg", type=float, default=109.0)
    parser.add_argument("--server-dir", required=True)
    parser.add_argument("--lotis-dir", default=str(PROJECT_ROOT.parent / "lotis"))
    parser.add_argument("--catalog", default=str(PROJECT_ROOT / "memory_nav/routes/memory_route.json"))
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()
    dispatcher = Dispatcher(args.method, args.config, args.hfov_deg, args.server_dir, args.lotis_dir, args.catalog)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/health":
                self.send_error(404)
                return
            body = json.dumps({"service": "memory-nav", "method": dispatcher.method}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/process":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 65536:
                    raise ValueError("请求长度无效")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict):
                    raise ValueError("请求必须是 JSON 对象")
                result, status = dispatcher.start(data), 200
            except (ValueError, KeyError, OSError, json.JSONDecodeError) as exc:
                result, status = {"ok": False, "error": str(exc)}, 400
            except RuntimeError as exc:
                result, status = {"ok": False, "error": str(exc)}, 409
            print(f"记忆导航请求结果：{result}", flush=True)
            body = json.dumps(result, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    def shutdown(_signum, _frame):
        threading.Thread(target=httpd.shutdown, daemon=True).start()
    signal.signal(signal.SIGHUP, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    print(f"记忆导航分发服务已启动：127.0.0.1:{args.port}/process，方法={args.method}", flush=True)
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        dispatcher.stop()


if __name__ == "__main__":
    main()
