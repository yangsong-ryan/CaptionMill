from __future__ import annotations

import json
import os
import secrets
import subprocess
import sys
import threading
import webbrowser
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from captionmill.batch import BatchManager, BatchSettings


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEB_ROOT = Path(__file__).resolve().parent / "web"


class WebApplicationState:
    """仅保存在内存中的前台运行状态，不在用户目录写配置。"""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.worker_thread: threading.Thread | None = None
        self.running = False
        self.stop_requested = False
        self.message = "等待选择视频目录"
        self.last_error: str | None = None
        self.completed_in_run = 0

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "running": self.running,
                "stop_requested": self.stop_requested,
                "message": self.message,
                "last_error": self.last_error,
                "completed_in_run": self.completed_in_run,
            }

    def start(self, payload: dict[str, Any]) -> None:
        with self.lock:
            if self.running:
                raise RuntimeError("当前已有批量任务正在运行")
            self.running = True
            self.stop_requested = False
            self.last_error = None
            self.completed_in_run = 0
            self.message = "正在准备批量任务"
            self.stop_event.clear()
        self.worker_thread = threading.Thread(
            target=self._run_batch, args=(payload,), daemon=True, name="captionmill-web-batch"
        )
        self.worker_thread.start()

    def request_stop(self) -> None:
        with self.lock:
            if not self.running:
                return
            self.stop_requested = True
            self.message = "已请求停止：不再启动新视频，等待当前视频结束"
        self.stop_event.set()

    def set_message(self, message: str, error: str | None = None) -> None:
        with self.lock:
            self.message = message
            self.last_error = error

    def _run_batch(self, payload: dict[str, Any]) -> None:
        manager: BatchManager | None = None
        try:
            input_dir = Path(str(payload["input_dir"])).expanduser().resolve()
            output_root = Path(str(payload["output_root"])).expanduser().resolve()
            workers = int(payload.get("workers", 2))
            raw_job_ids = payload.get("job_ids") or []
            selected_job_ids = [int(job_id) for job_id in raw_job_ids] or None
            manager = BatchManager(output_root)
            recovered = manager.recover()
            discovered = manager.store.scan_directory(input_dir)
            paid_config = None
            if bool(payload.get("enable_paid_review", True)):
                paid_config = str((PROJECT_ROOT / "config" / "paid_ocr.toml").resolve())
            settings = BatchSettings(
                output_root=str(output_root),
                paid_ocr_config=paid_config,
                sample_rate=float(payload.get("sample_rate", 2.0)),
                skip_start=float(payload.get("skip_start", 10.0)),
                skip_end=float(payload.get("skip_end", 35.0)),
            )
            with self.lock:
                scope = (
                    f"所选 {len(selected_job_ids)} 个任务中处于等待状态的任务"
                    if selected_job_ids is not None
                    else "全部等待任务"
                )
                self.message = (
                    f"发现 {discovered} 个视频，恢复 {recovered} 个中断任务，"
                    f"正在使用 {workers} 个进程处理{scope}"
                )

            def on_result(_result: object) -> None:
                with self.lock:
                    self.completed_in_run += 1

            results = manager.run(
                settings,
                workers=workers,
                should_stop=self.stop_event.is_set,
                on_result=on_result,
                job_ids=selected_job_ids,
            )
            success_count = sum(item.success for item in results)
            failed_count = len(results) - success_count
            with self.lock:
                if self.stop_requested:
                    self.message = (
                        f"已安全停止：本次完成 {len(results)} 个，"
                        "尚未启动的任务保持等待状态"
                    )
                else:
                    self.message = (
                        f"本次处理完成：成功 {success_count} 个，失败 {failed_count} 个"
                    )
        except BaseException as exc:
            with self.lock:
                self.last_error = str(exc)
                self.message = f"批量任务异常：{exc}"
        finally:
            if manager is not None:
                manager.close()
            with self.lock:
                self.running = False


class CaptionMillWebServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int]) -> None:
        super().__init__(address, CaptionMillRequestHandler)
        self.app_state = WebApplicationState()
        self.session_token = secrets.token_urlsafe(32)


class CaptionMillRequestHandler(BaseHTTPRequestHandler):
    server: CaptionMillWebServer

    def log_message(self, format_value: str, *args: object) -> None:
        print(f"Web: {format_value % args}")

    def _common_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._common_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, message: str, status: int = 400) -> None:
        self._send_json({"ok": False, "error": message}, status)

    def _authorized(self) -> bool:
        return secrets.compare_digest(
            self.headers.get("X-CaptionMill-Token", ""), self.server.session_token
        )

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 1_000_000:
            raise ValueError("请求内容为空或过大")
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("请求必须是 JSON 对象")
        return payload

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            template = (WEB_ROOT / "index.html").read_text(encoding="utf-8")
            body = template.replace("__CAPTIONMILL_TOKEN__", self.server.session_token).encode(
                "utf-8"
            )
            self.send_response(HTTPStatus.OK)
            self._common_headers()
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'",
            )
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path.startswith("/api/") and not self._authorized():
            self._send_error_json("无效的本机会话令牌", HTTPStatus.FORBIDDEN)
            return
        if parsed.path == "/api/status":
            self._send_json({"ok": True, **self.server.app_state.snapshot()})
            return
        if parsed.path == "/api/jobs":
            output_root_value = parse_qs(parsed.query).get("output_root", [""])[0].strip()
            if not output_root_value:
                self._send_json({"ok": True, "counts": {}, "jobs": []})
                return
            output_root = Path(output_root_value).expanduser().resolve()
            database = output_root / "captionmill.db"
            if not database.is_file():
                self._send_json({"ok": True, "counts": {}, "jobs": []})
                return
            manager = BatchManager(output_root)
            try:
                jobs = manager.store.list_jobs()
            finally:
                manager.close()
            counts: dict[str, int] = {}
            for job in jobs:
                status = str(job["status"])
                counts[status] = counts.get(status, 0) + 1
            self._send_json({"ok": True, "counts": counts, "jobs": jobs})
            return
        self._send_error_json("页面不存在", HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if not self._authorized():
            self._send_error_json("无效的本机会话令牌", HTTPStatus.FORBIDDEN)
            return
        try:
            payload = self._read_json()
            if parsed.path == "/api/scan":
                self._handle_scan(payload)
            elif parsed.path == "/api/run":
                self.server.app_state.start(payload)
                self._send_json({"ok": True})
            elif parsed.path == "/api/stop":
                self.server.app_state.request_stop()
                self._send_json({"ok": True})
            elif parsed.path == "/api/reset":
                self._handle_reset(payload)
            elif parsed.path == "/api/open-output":
                self._handle_open_output(payload)
            else:
                self._send_error_json("接口不存在", HTTPStatus.NOT_FOUND)
        except (FileNotFoundError, ValueError, RuntimeError, KeyError) as exc:
            self._send_error_json(str(exc))

    def _ensure_idle(self) -> None:
        if self.server.app_state.snapshot()["running"]:
            raise RuntimeError("批量任务运行时不能执行该操作")

    def _handle_scan(self, payload: dict[str, Any]) -> None:
        self._ensure_idle()
        input_dir = Path(str(payload["input_dir"])).expanduser().resolve()
        output_root = Path(str(payload["output_root"])).expanduser().resolve()
        manager = BatchManager(output_root)
        try:
            recovered = manager.recover()
            discovered = manager.store.scan_directory(input_dir)
        finally:
            manager.close()
        self.server.app_state.set_message(
            f"扫描完成：发现 {discovered} 个视频，恢复 {recovered} 个中断任务"
        )
        self._send_json(
            {"ok": True, "discovered": discovered, "recovered": recovered}
        )

    def _handle_reset(self, payload: dict[str, Any]) -> None:
        self._ensure_idle()
        output_root = Path(str(payload["output_root"])).expanduser().resolve()
        raw_ids = payload.get("job_ids") or []
        job_ids = [int(value) for value in raw_ids]
        if not job_ids:
            raise ValueError("请先选择需要重新处理的任务")
        manager = BatchManager(output_root)
        try:
            reset_count = manager.store.reset_jobs(job_ids, output_root)
        finally:
            manager.close()
        self._send_json({"ok": True, "reset_count": reset_count})

    def _handle_open_output(self, payload: dict[str, Any]) -> None:
        output_root = Path(str(payload["output_root"])).expanduser().resolve()
        if not output_root.is_dir():
            raise FileNotFoundError(output_root)
        if sys.platform == "win32":
            os.startfile(str(output_root))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(output_root)])
        else:
            subprocess.Popen(["xdg-open", str(output_root)])
        self._send_json({"ok": True})


def serve_web(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    if host not in {"127.0.0.1", "localhost", "::1", "0.0.0.0"}:
        raise ValueError("监听地址只支持本机地址或 0.0.0.0")
    server = CaptionMillWebServer((host, port))
    url = f"http://127.0.0.1:{server.server_port}/"
    if host == "0.0.0.0":
        print(f"CaptionMill Web 前台已启动，监听所有 IPv4 网卡：{host}:{server.server_port}")
        print("请使用这台 Linux 的 IP 地址访问，不要使用 0.0.0.0 作为浏览器地址。")
    else:
        print(f"CaptionMill 本地前台已启动：{url}")
    print("按 Ctrl+C 可以关闭。视频和任务数据不会上传到这个网页。")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("正在关闭 CaptionMill 本地前台……")
    finally:
        server.app_state.request_stop()
        server.server_close()
