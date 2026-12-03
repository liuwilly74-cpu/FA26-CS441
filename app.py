"""Serve the prompt injection demo on this computer."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from urllib.parse import urlsplit

from detector import Detector, ROOT
from evaluate import summary


PAGES = {"/": ("index.html", "text/html"),
         "/styles.css": ("styles.css", "text/css"),
         "/app.js": ("app.js", "text/javascript")}
MAX_CHARACTERS = 16000
MAX_REQUEST_BYTES = 256000


def create_server(port=7860):
    detector = Detector.load()
    evaluation = summary(detector)

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, data, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'none'; style-src 'self'; script-src 'self'; "
                             "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, status, value):
            self.respond(status, json.dumps(value).encode("utf-8"), "application/json")

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/evaluation.json":
                self.send_json(200, evaluation)
            elif path in PAGES:
                filename, content_type = PAGES[path]
                self.respond(200, (ROOT / "web" / filename).read_bytes(), content_type)
            else:
                self.send_json(404, {"error": "Page not found."})

        def do_POST(self):
            if urlsplit(self.path).path != "/api/scan":
                self.send_json(404, {"error": "Page not found."})
                return
            if self.headers.get_content_type() != "application/json":
                self.send_json(415, {"error": "Use application/json."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_REQUEST_BYTES:
                    self.send_json(413, {"error": "Request body is too large or empty."})
                    return
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                texts = payload.get("texts") if isinstance(payload, dict) else None
                if (not isinstance(texts, list) or not 1 <= len(texts) <= 2
                        or any(not isinstance(text, str) or not text.strip()
                               or len(text) > MAX_CHARACTERS for text in texts)):
                    raise ValueError
            except ValueError:
                self.send_json(400, {"error": "Enter one or two nonempty passages of up to 16,000 characters each."})
                return
            self.send_json(200, {"results": [detector.scan(text) for text in texts]})

        def log_message(self, _format, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    with create_server(args.port) as server:
        print(f"Open http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
