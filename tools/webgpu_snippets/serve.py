"""Optional static HTTP server for the PhysX 5.9 WebGPU GPU Snippets Demo.

NOTE: The demo works directly via local double-click (file://index.html) and on
any static host / CDN with zero backend and zero COOP/COEP headers. This script
is kept purely as a convenience for local HTTP preview or testing ?cdn=... CORS.
"""
from __future__ import annotations

import argparse
import functools
import http.server
import mimetypes
from pathlib import Path
import socket
import sys
import threading
import webbrowser


ROOT_DIR = Path(__file__).resolve().parent


def register_mime_types() -> None:
    mimetypes.init()
    mimetypes.add_type("application/wasm", ".wasm")
    mimetypes.add_type("application/javascript", ".js")
    mimetypes.add_type("application/json", ".json")
    mimetypes.add_type("application/octet-stream", ".data")
    mimetypes.add_type("text/html; charset=utf-8", ".html")


class DemoHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".wasm": "application/wasm",
        ".js": "application/javascript",
        ".json": "application/json",
        ".data": "application/octet-stream",
        ".html": "text/html; charset=utf-8",
    }

    def end_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length > 0:
            _ = self.rfile.read(length)
        if self.path.split("?", 1)[0] in ("/log", "/report"):
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"ok")
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, fmt: str, *args) -> None:
        return


class ExclusiveHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = False

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def bind_server(host: str, requested_port: int | None, handler) -> ExclusiveHTTPServer:
    if requested_port is not None:
        return ExclusiveHTTPServer((host, requested_port), handler)

    last_err: OSError | None = None
    for port in range(8090, 8111):
        try:
            return ExclusiveHTTPServer((host, port), handler)
        except OSError as exc:
            last_err = exc
    raise OSError(f"No free port available in 8090..8110 on {host}") from last_err


def main() -> int:
    parser = argparse.ArgumentParser(description="Serve PhysX 5.9 WebGPU Snippets Demo.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Listen port (default: 8090, auto-fallback 8090..8110 if omitted)",
    )
    parser.add_argument("--open", action="store_true", help="Open the demo URL in default browser")
    parser.add_argument("--snippet", default="", help="Initial snippet id (default: gallery index.html)")
    parser.add_argument("--solver", choices=("tgs", "avbd"), default="", help="Optional initial cloth solver")
    args = parser.parse_args()

    register_mime_types()
    handler = functools.partial(DemoHandler, directory=str(ROOT_DIR))
    srv = bind_server(args.host, args.port, handler)
    actual_port = srv.server_address[1]
    url_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    if args.snippet or args.solver:
        snip = args.snippet or "deformable_surface"
        url = f"http://{url_host}:{actual_port}/viewer.html?snippet={snip}"
        if args.solver == "avbd":
            url += "&solver=avbd"
    else:
        url = f"http://{url_host}:{actual_port}/index.html"

    print(f"[SERVE] PhysX WebGPU Demo running at {url}", flush=True)
    print(f"[SERVE] Directory: {ROOT_DIR}", flush=True)
    print("[SERVE] Press Ctrl+C to stop.", flush=True)

    if args.open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[SERVE] Stopping server...", flush=True)
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
