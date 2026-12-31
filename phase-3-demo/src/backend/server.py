"""Loopback-only HTTP API. No uploaded content stored or logged."""
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path

FRONT = Path(__file__).resolve().parents[1] / "frontend"
ASSETS = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/research.js": ("research.js", "text/javascript"),
          "/test-results.json": ("test-results.json", "application/json"),
          "/style.css": ("style.css", "text/css")}
MAX_BYTES = 1024 * 1024
METHODS = ("E0", "E1", "E2", "E3", "E4", "E5")


def parse(payload, *, include_labels=False):
    labels = []
    if not isinstance(payload, dict) or ("text" in payload) == ("csv" in payload):
        raise ValueError("Cần một bình luận hoặc tệp CSV.")
    methods = payload.get("methods", list(METHODS))
    if not isinstance(methods, list) or any(m not in METHODS for m in methods):
        raise ValueError("Phương pháp không hợp lệ.")
    methods = [m for m in METHODS if m == "E0" or m in methods]
    if "csv" in payload:
        data = payload["csv"]
        if not isinstance(data, str):
            raise ValueError("CSV phải là văn bản UTF-8.")
        data = data.lstrip("\ufeff")
        header = data.split("\n", 1)[0]
        delimiter = max(",;\t", key=header.count)
        reader = csv.DictReader(io.StringIO(data, newline=""), delimiter=delimiter, strict=True)
        fields = reader.fieldnames or []
        key = next((k for k in fields if k.strip().lower() in ("content", "text", "comment")), None)
        if key is None or fields.count(key) != 1:
            raise ValueError("CSV cần cột content, text hoặc comment.")
        targets = [k for k in fields if k.strip().lower() == "label"]
        if len(targets) > 1:
            raise ValueError("CSV có nhiều cột label.")
        texts = []
        for row in reader:
            if None in row:
                raise ValueError(f"CSV thừa cột tại dòng {reader.line_num}.")
            if targets:
                value = (row[targets[0]] or "").strip()
                if value not in ("", "0", "1"):
                    raise ValueError(f"Dòng {reader.line_num}: label cần là 0, 1 hoặc trống.")
                labels.append(int(value) if value else None)
            texts.append(row[key])
            if len(texts) > 100:
                raise ValueError("Tối đa 100 bình luận mỗi lần.")
        if not texts:
            raise ValueError("CSV không có bình luận.")
    else:
        texts = [payload["text"]]
    for i, text in enumerate(texts, 1):
        if not isinstance(text, str) or not text.strip() or len(text) > 1000:
            raise ValueError(f"Bình luận {i} cần từ 1 đến 1.000 ký tự.")
        text.encode("utf8")
    return (texts, methods, labels) if include_labels else (texts, methods)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def trusted(self):
        host = f"127.0.0.1:{self.server.server_port}"
        return (self.headers.get("Host") == host and
                self.headers.get("Origin", "http://" + host) == "http://" + host)

    def send(self, data, status=200, mime="application/json"):
        if not isinstance(data, bytes):
            data = json.dumps(data, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self.trusted():
            return self.send({}, 403)
        if self.path == "/api/status":
            return self.send(dict(self.server.engine.status(), methods=METHODS))
        if self.path not in ASSETS:
            return self.send({}, 404)
        filename, mime = ASSETS[self.path]
        self.send((FRONT / filename).read_bytes(), mime=mime)

    def do_POST(self):
        if not self.trusted():
            return self.send({}, 403)
        if self.path != "/api/analyze":
            return self.send({}, 404)
        if self.headers.get_content_type() != "application/json":
            return self.send({"error": "Cần application/json."}, 415)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BYTES:
                return self.send({"error": "Dữ liệu trống hoặc vượt 1 MB."}, 413)
            texts, methods, labels = parse(json.loads(self.rfile.read(size)), include_labels=True)
        except (ValueError, csv.Error) as exc:
            return self.send({"error": str(exc)}, 400)
        try:
            result = self.server.engine.analyze(texts, methods)
        except Exception:
            return self.send({"error": "Không thể xử lý. Kiểm tra checkpoint và bộ nhớ."}, 500)
        if labels:
            for row, truth in zip(result["items"], labels, strict=True):
                row["truth"] = truth
        self.send(result)


def serve(engine, port):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.engine = engine
    return server
