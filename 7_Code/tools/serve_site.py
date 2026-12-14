"""Serve the public site from the project folder with the same layout Vercel builds (vercel_build.sh): the live lab
at /, NeuraFlow Studio at /studio/ and the design system at /design/. For checking a change before it is published.

    python 7_Code/tools/serve_site.py [--port 8099]

Then open http://127.0.0.1:8099/ and http://127.0.0.1:8099/studio/ in Chrome or Edge.
"""
import argparse
import functools
import http.server
import os
import posixpath
import urllib.parse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MOUNTS = [("/studio/", os.path.join(ROOT, "NeuraFlow_Studio", "web", "studio")),
          ("/design/", os.path.join(ROOT, "NeuraFlow_Studio", "web", "design")),
          ("/", os.path.join(ROOT, "NeuraFlow_App"))]


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm",
                      ".onnx": "application/octet-stream", ".json": "application/json"}

    def translate_path(self, path):
        path = urllib.parse.unquote(path.split("?", 1)[0].split("#", 1)[0])
        if path == "/studio":
            path = "/studio/"
        for prefix, folder in MOUNTS:
            if path.startswith(prefix):
                rest = posixpath.normpath(path[len(prefix):]).lstrip("/")
                if rest in (".", ""):
                    rest = ""
                parts = [p for p in rest.split("/") if p and p not in (".", "..")]
                return os.path.join(folder, *parts)
        return os.path.join(MOUNTS[-1][1], "index.html")

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):  # quiet: only errors
        if args and str(args[1])[:1] in "45":
            super().log_message(fmt, *args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8099)
    a = ap.parse_args()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), functools.partial(Handler, directory=ROOT))
    print(f"serving the site on http://127.0.0.1:{a.port}/ (Studio at /studio/)")
    srv.serve_forever()


if __name__ == "__main__":
    main()
