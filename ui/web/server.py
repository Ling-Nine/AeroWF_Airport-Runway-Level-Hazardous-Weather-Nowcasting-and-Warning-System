"""零依赖 HTTP 服务 —— 只做路由与静态文件，业务在 `state.py` / `live.py`。

    GET  /                          看板页面
    GET  /static/*                  静态资源（app.js / style.css）
    GET  /api/meta                  数据源 + 模型 + 阈值 + 口径声明
    GET  /api/frames?icao=ZBAA      帧列表（时间轴一次性拿全）
    GET  /api/snapshot?icao=&i=     单帧全量快照（回放模式）
    GET  /api/latency?icao=         时延 p50/p95/p99 + 后端信息

实时流（"实时"作为卖点的部分）：

    GET  /api/live/status           推送器状态 + 连续段候选 + 口径声明
    GET  /api/live/stream           **Server-Sent Events**：每 tick 推一帧快照
    POST /api/live/control          {action: start|pause|resume|reset, icao, rate_s, from_pos}

用 Python 标准库 `http.server`，不引第三方依赖（本机没有 fastapi/flask，
且演示环境要求断网可跑）。
"""

from __future__ import annotations

import contextlib
import json
import math
import mimetypes
import os
import posixpath
import queue
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, unquote, urlparse

from .state import DEFAULT_SPAN_MIN, DashboardState

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
MAX_QUERY_LEN = 4096
MAX_BODY_LEN = 64 * 1024
#: SSE 心跳间隔（秒）—— 防止代理/浏览器把长连接判死
SSE_KEEPALIVE_S = 15.0
#: action -> 是否合法
LIVE_ACTIONS = {"start", "pause", "resume", "reset", "status"}


def _finite(obj: Any) -> Any:
    """递归把非有限浮点换成 None。

    **必须做**。Python 的 ``json.dumps`` 默认允许 NaN / Infinity，会输出 ``NaN``
    这种**非法 JSON 字面量**；浏览器的 ``JSON.parse`` 遇到它直接抛错。实测：一个含
    NaN 的窗口会让该机场**所有**快照都取不到（每个快照都带 24h 序列），界面上只表现为
    "取帧失败"，而服务端一声不吭 —— 排查成本极高。

    配合 ``allow_nan=False`` 使用：万一将来有别的路径漏出 NaN，会**当场抛错**，
    而不是悄悄发一份非法 JSON 出去。
    """
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


class DashboardHandler(BaseHTTPRequestHandler):
    """看板请求处理器。`state` / `feed` 由 `serve()` 注入为类属性。"""

    state: DashboardState
    feed: Any = None
    server_version = "AIC-AeroWF-Dashboard/1.0"
    protocol_version = "HTTP/1.1"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        #: 客户端已断开时置位，后续不再尝试写响应（否则会在死 socket 上再抛一次）
        self._client_gone = False
        super().__init__(*args, **kwargs)

    # ------------------------------------------------------------------ 工具

    def log_message(self, fmt: str, *args: Any) -> None:
        # 保持终端干净（录屏时不要刷屏）：4xx/5xx 才打，且客户端断开不打
        if args and str(args[0]).startswith(("4", "5")):
            super().log_message(fmt, *args)

    def handle_one_request(self) -> None:
        """吞掉"客户端提前断开"这类正常网络事件。

        浏览器刷新、关页面、取消预取、或复用已被服务端关掉的 keep-alive 连接时，
        都会在读写过程中抛 ConnectionAborted/ConnectionReset/BrokenPipe。
        这是 HTTP 的正常现象，**不是业务错误** —— 不打栈、不回 500。
        """
        try:
            super().handle_one_request()
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            self._client_gone = True
            self.close_connection = True

    def _send(self, code: int, body: bytes, ctype: str,
              extra: Optional[Dict[str, str]] = None) -> None:
        if self._client_gone:
            return
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
                self.wfile.flush()
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            # 客户端在响应写完之前走了。丢弃本次响应即可，不再尝试写任何东西。
            self._client_gone = True
            self.close_connection = True

    def _json(self, obj: Any, code: int = 200) -> None:
        body = json.dumps(_finite(obj), ensure_ascii=False,
                          allow_nan=False).encode("utf-8")
        self._send(code, body, "application/json; charset=utf-8")

    def _error(self, code: int, msg: str) -> None:
        self._json({"error": msg, "code": code}, code)

    # ------------------------------------------------------------------ 路由

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler 约定
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        query = parse_qs(parsed.query[:MAX_QUERY_LEN])

        try:
            if path in ("/", "/index.html"):
                return self._static("index.html")
            if path.startswith("/static/"):
                return self._static(path[len("/static/"):])
            if path == "/api/meta":
                return self._json(self.state.meta())
            if path == "/api/frames":
                icao = self._icao(query)
                start = (query.get("start", [""])[0] or "").strip() or None
                raw_span = (query.get("span_min", [""])[0] or "").strip()
                span = DEFAULT_SPAN_MIN
                if raw_span:
                    if not raw_span.lstrip("-").isdigit():
                        return self._error(
                            400, "参数 span_min 必须是整数分钟（0 = 到数据末尾）")
                    span = max(0, int(raw_span))
                return self._json(self.state.frames(icao, start=start, span_min=span))
            if path == "/api/range":
                return self._json(self.state.range_info(self._icao(query)))
            if path == "/api/snapshot":
                icao = self._icao(query)
                raw_i = query.get("i", [""])[0]
                if not raw_i.lstrip("-").isdigit():
                    return self._error(400, "缺少或非法的参数 i（帧序号）")
                return self._json(self.state.snapshot(icao, int(raw_i)))
            if path == "/api/atc":
                icao = self._icao(query)
                raw_i = query.get("i", ["0"])[0]
                if not raw_i.lstrip("-").isdigit():
                    raw_i = "0"
                snap = self.state.snapshot(icao, int(raw_i))
                return self._json(snap.get("atc") or {})
            if path == "/api/latency":
                return self._json(self.state.latency(self._icao(query)))
            if path == "/api/live/status":
                return self._live_status()
            if path == "/api/live/stream":
                return self._live_stream()
            if path == "/favicon.ico":
                return self._send(204, b"", "image/x-icon")
            return self._error(404, f"未找到 {path}")
        except KeyError as exc:
            return self._error(404, str(exc))
        except FileNotFoundError as exc:
            return self._error(404, str(exc))
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            # 客户端断开：正常网络事件，静默丢弃
            self._client_gone = True
            self.close_connection = True
            return
        except Exception as exc:  # pragma: no cover - 兜底，避免整个服务挂掉
            import traceback
            traceback.print_exc()
            if self._client_gone:
                return
            return self._error(500, f"{type(exc).__name__}: {exc}")

    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        try:
            if path == "/api/live/control":
                return self._live_control()
            return self._error(404, f"未找到 {path}")
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            self._client_gone = True
            self.close_connection = True
            return
        except Exception as exc:  # pragma: no cover
            import traceback
            traceback.print_exc()
            if self._client_gone:
                return
            return self._error(500, f"{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------ 实时流

    def _live_status(self) -> None:
        if self.feed is None:
            return self._error(503, "实时推送未启用（用 --no-live 关闭了）")
        self._json(self.feed.status)

    def _live_control(self) -> None:
        if self.feed is None:
            return self._error(503, "实时推送未启用")
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY_LEN:
            return self._error(400, "请求体为空或过大")
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        except (ValueError, UnicodeDecodeError) as exc:
            return self._error(400, f"请求体不是合法 JSON：{exc}")

        action = str(body.get("action") or "start").lower()
        if action not in LIVE_ACTIONS:
            return self._error(400, f"未知 action={action!r}，可选 {sorted(LIVE_ACTIONS)}")

        icao = (body.get("icao") or "").strip().upper() or None
        if icao and icao not in self.state.airports():
            return self._error(404, f"没有机场 {icao}")

        if action == "pause":
            return self._json(self.feed.pause())
        if action == "resume":
            return self._json(self.feed.resume())
        if action == "reset":
            return self._json(self.feed.reset(from_pos=int(body.get("from_pos") or 0)))
        if action == "status":
            return self._json(self.feed.status)
        return self._json(self.feed.start(
            icao=icao,
            rate_s=body.get("rate_s"),
            from_pos=(int(body["from_pos"]) if body.get("from_pos") is not None else None),
        ))

    def _live_stream(self) -> None:
        """Server-Sent Events：每 tick 推一帧，客户端断线即结束本线程。"""
        if self.feed is None:
            return self._error(503, "实时推送未启用")

        sub = self.feed.subscribe()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            # 关闭 Nagle，保证逐帧及时到达
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            self._sse({"event": "hello", "data": self.feed.status})
            last = time.time()
            while True:
                try:
                    item = sub.q.get(timeout=1.0)
                except queue.Empty:
                    if time.time() - last >= SSE_KEEPALIVE_S:
                        # 心跳注释行，不算事件；写失败即视为客户端断开
                        try:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                            self._client_gone = True
                            break
                        last = time.time()
                    continue
                if item is None:          # 关闭信号
                    break
                if not self._sse(item):
                    break
                last = time.time()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass          # 客户端关页面了，正常网络事件
        except Exception as exc:  # pragma: no cover
            # 真正的问题（不是客户端断开）：打出来，否则会被静默吞掉
            import traceback
            traceback.print_exc()
            with contextlib.suppress(Exception):
                self._sse({"event": "error", "data": {"error": f"{type(exc).__name__}: {exc}"}})
        finally:
            self.feed.unsubscribe(sub)
            self.close_connection = True

    def _sse(self, item: Dict[str, Any]) -> bool:
        """写一条 SSE 事件。返回 False 表示客户端已断开。"""
        if self._client_gone:
            return False
        event = item.get("event", "message")
        data = json.dumps(item.get("data"), ensure_ascii=False)
        try:
            self.wfile.write(f"event: {event}\ndata: {data}\n\n".encode("utf-8"))
            self.wfile.flush()
            return True
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            self._client_gone = True
            return False

    # ------------------------------------------------------------------ 实现

    def _icao(self, query: Dict[str, list]) -> str:
        icao = (query.get("icao", [""])[0] or "").strip().upper()
        airports = self.state.airports()
        if not icao:
            if not airports:
                raise KeyError("数据源里没有任何机场")
            return airports[0]
        if icao not in airports:
            raise KeyError(f"数据源里没有机场 {icao}（可选：{', '.join(airports)}）")
        return icao

    def _static(self, rel: str) -> None:
        # 防目录穿越：规范化后必须仍在 STATIC_DIR 内
        safe = posixpath.normpath("/" + rel.replace("\\", "/")).lstrip("/")
        full = os.path.abspath(os.path.join(STATIC_DIR, safe))
        if not full.startswith(os.path.abspath(STATIC_DIR) + os.sep) or not os.path.isfile(full):
            return self._error(404, f"静态资源不存在：{rel}")
        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        with open(full, "rb") as f:
            self._send(200, f.read(), ctype)


class _DashboardServer(ThreadingHTTPServer):
    """看板 HTTP 服务。

    **Windows 上必须关掉 `allow_reuse_address`**：那里 `SO_REUSEADDR` 的语义是
    "允许抢占"，两个进程都能成功绑定同一端口，请求随即被分给其中一个 —— 实测用户
    就同时跑起了两个 8848，表现为界面时好时坏、数字对不上。关掉后第二次启动会直接
    报"仅允许使用每个套接字地址一次"，而不是悄悄双开。
    非 Windows 保留它（避免 TIME_WAIT 期间无法重启）。
    """

    allow_reuse_address = os.name != "nt"
    daemon_threads = True


def serve(
    state: DashboardState,
    host: str = "127.0.0.1",
    port: int = 8848,
    quiet: bool = False,
    feed: Any = None,
) -> int:
    """起服务并阻塞。Ctrl+C 退出。返回进程退出码（0 正常，1 起不来）。"""
    DashboardHandler.state = state
    DashboardHandler.feed = feed
    try:
        httpd = _DashboardServer((host, port), DashboardHandler)
    except OSError as exc:
        print(f"  ✗ 无法绑定 {host}:{port} —— {exc}", file=sys.stderr)
        print(f"    多半已有一个实例在跑。先关掉它，或用 --port 换一个端口。", file=sys.stderr)
        return 1

    if not quiet:
        m = state.meta()
        horizons = (m.get("model") or {}).get("horizons") or []
        print("=" * 74)
        print("  AIC · 跑道级危险天气临近预警看板")
        print("=" * 74)
        print(f"  地址        http://{host}:{port}/")
        print(f"  实时流      http://{host}:{port}/api/live/stream  （SSE）")
        d = m["data"]
        print(f"  数据        {d['data_dir']}  split={d['split']}  "
              f"{len(d['airports'])} 个机场")
        print(f"  机场        {', '.join(m['airports'])}")
        print(f"  模型        风险 {os.path.basename(state.checkpoint)}"
              f" + 预报 {os.path.basename(state.forecast_checkpoint)}"
              + (f"　时程 {'/'.join(str(h) for h in horizons)}" if horizons else ""))
        if m.get("model", {}).get("error"):
            print(f"  ⚠ 模型信息读取失败：{m['model']['error']}")
        print(f"  归一化      {m['bounds_path'] or '未找到 bounds.json'}")
        if m["bounds_warning"]:
            print(f"  ⚠ {m['bounds_warning']}")
        if feed is not None:
            print(f"  实时推送    已启用 · {feed.rate_label}")
            print(f"              默认机场 {feed.icao}，起始帧 {feed.initial_pos}，"
                  f"{'循环' if feed.loop else '播完停止'}")
        else:
            print("  实时推送    已关闭（--no-live）")
        print("=" * 74)
        print("  数据按机场惰性载入：全量 108404 帧的 Window 数组要 3410 MB，故只有")
        print("  轻量帧索引常驻（约 2 MB/机场），窗口按需重建（实测 0.05 ms/帧）。")
        print("  首次访问某机场要载入 + 建索引（约 2~3 s），之后切帧不再读盘。")
        print("  实时模式下每次 tick 走一次真实推理（LiveStreamSource 攒帧 → 模型）。")
        print("  界面上的时延同时给出「在线 batch=1」与「摊薄 batch=16」两个口径；")
        print("  量化结论见抽屉「实测时延与量化」（INT8 实测更慢且结论不一致，故未采用）。")
        print("  Ctrl+C 退出。")
        # 横幅之后就是阻塞的 serve_forever()。stdout 被重定向到文件时是块缓冲，
        # 不刷一次的话横幅会一直卡在缓冲区里（只有进程退出才可能出来，被强杀则永远不出来）。
        sys.stdout.flush()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        if feed is not None:
            feed.stop()
        httpd.server_close()
    return 0
