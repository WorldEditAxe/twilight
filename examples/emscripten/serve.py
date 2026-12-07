#!/usr/bin/env python3
"""Serves the built demo (dist/, from ./build.sh) over HTTP.

    ./serve.py [port] [directory]      # then open http://localhost:<port>/

Only static files, so any static web server works as well. WebGPU needs a secure context: localhost is one, another host
name needs HTTPS.
"""
import functools
import http.server
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = "examples/emscripten/index.html"


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".mjs": "text/javascript",
        ".js": "text/javascript",
        ".wasm": "application/wasm",
    }

    def do_GET(self):
        if self.path in ("", "/"):
            self.send_response(302)
            self.send_header("Location", "/" + PAGE)
            self.end_headers()
            return
        super().do_GET()

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):
        if os.environ.get("DEMO_QUIET") != "1":
            super().log_message(fmt, *args)


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    root = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(HERE, "dist")
    if not os.path.isfile(os.path.join(root, PAGE)):
        sys.exit(f"{os.path.join(root, PAGE)} is missing: run ./build.sh first")
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=root))
    print(f"http://localhost:{server.server_address[1]}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
