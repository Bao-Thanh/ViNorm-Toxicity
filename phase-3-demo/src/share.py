"""Start a temporary password-protected HTTPS demo from the checkpoint machine."""
import base64
from contextlib import contextmanager
import hmac
from http.server import ThreadingHTTPServer
import os
from pathlib import Path
import queue
import re
import secrets
import shutil
import subprocess
import sys
import threading

import app  # Configure the Phase 1 and Phase 2 import paths.
from backend.server import Handler

LINK = re.compile(r"https://([a-z0-9-]+\.trycloudflare\.com)(?=[\s/|]|$)")


class ShareHandler(Handler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def parse_request(self):
        if not super().parse_request():
            return False
        host = self.server.public_host
        if (not host or self.headers.get("Host") != host or
                self.headers.get("X-Forwarded-Proto") != "https" or
                self.headers.get("Origin", "https://" + host) != "https://" + host):
            self.send({}, 403)
            return False
        supplied = self.headers.get("Authorization", "").encode("latin1")
        if not hmac.compare_digest(supplied, self.server.authorization):
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="ViNorm"')
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return False
        self.authenticated = True
        return True

    def trusted(self):
        return getattr(self, "authenticated", False)

    def do_POST(self):
        if not self.server.slot.acquire(blocking=False):
            return self.send({"error": "Đang xử lý yêu cầu khác. Vui lòng thử lại."}, 429)
        try:
            super().do_POST()
        finally:
            self.server.slot.release()

    def send(self, data, status=200, mime="application/json"):
        if isinstance(data, dict) and data.get("errors"):
            data = dict(data, errors={key: "Không khả dụng trên máy chủ" for key in data["errors"]})
        super().send(data, status, mime)


def share_server(engine, password):
    server = ThreadingHTTPServer(("127.0.0.1", 0), ShareHandler)
    server.engine = engine
    server.public_host = None
    server.slot = threading.Lock()
    server.authorization = b"Basic " + base64.b64encode(("vinorm:" + password).encode())
    return server


def watch(stream, events):
    for line in stream:
        match = LINK.search(line)
        if match and match[1] != "www.trycloudflare.com":
            events.put(match[1])
        if "ERR" in line or "error" in line.lower():
            print(line.rstrip(), flush=True)
    events.put(None)


@contextmanager
def tunnel(binary, port):
    events = queue.Queue()
    proc = subprocess.Popen([binary, "tunnel", "--url", f"http://127.0.0.1:{port}"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf8", errors="replace")
    try:
        threading.Thread(target=watch, args=(proc.stdout, events), daemon=True).start()
        try:
            host = events.get(timeout=60)
        except queue.Empty:
            host = None
        if not host:
            raise SystemExit("No Quick Tunnel URL. Check cloudflared and your network.")
        yield host, proc
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        proc.stdout.close()


NAMES = ("cloudflared.exe", "cloudflared-windows-amd64.exe", "cloudflared.exe.exe")


def find_cloudflared():
    """Use PATH or a dedicated portable directory, never auto-run downloads."""
    configured = os.environ.get("CLOUDFLARED_EXE", "").strip().strip('"')
    if configured:
        path = Path(configured)
        if path.is_absolute() and path.is_file():
            return str(path)
        raise SystemExit(f"CLOUDFLARED_EXE không hợp lệ: {path}")
    found = shutil.which("cloudflared")
    if found:
        return found
    if sys.platform != "win32":
        raise SystemExit("Install cloudflared or set CLOUDFLARED_EXE to its absolute path.")
    return portable(Path(r"C:\cloudflared"), Path.home() / "Downloads")


def portable(directory, downloads):
    for name in NAMES:
        path = directory / name
        if path.is_file():
            return str(path)
    for name in NAMES:
        path = downloads / name
        if path.is_file():
            raise SystemExit(f"Tìm thấy {path}\nNếu đã tải từ Cloudflare, chuyển tệp vào "
                             f"{directory} rồi chạy lại share.py.")
    raise SystemExit(f"Không tìm thấy cloudflared. Tải bản Windows 64-bit Executable tại "
                     f"https://developers.cloudflare.com/tunnel/downloads/ và lưu vào "
                     f"{directory} rồi chạy lại share.py. Không cần cài MSI.")


def main():
    from vinorm_runtime import use_project_python
    use_project_python()
    from backend.engine import Engine
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    binary = find_cloudflared()
    print(f"Cloudflared: {binary}", flush=True)
    engine = Engine()
    issues = engine.status()["issues"]
    if issues["PhoBERT"]:
        raise SystemExit("Cần train xong Phase 2 trước khi chia sẻ. " + issues["PhoBERT"])
    print("Đang kiểm tra PhoBERT và nạp các mô hình trên máy…", flush=True)
    result = engine.analyze(["Mình ko mua."], ["E0", "E1", "E2", "E3"])
    if result["items"][0]["outputs"].get("E0", {}).get("prediction") is None:
        raise SystemExit(f"Không thể phân loại. {result['errors']}")
    for name, error in result["errors"].items():
        print(f"{name} chưa sẵn sàng: {error}")
    password = secrets.token_urlsafe(15)
    with share_server(engine, password) as server, tunnel(binary, server.server_port) as (host, proc):
        server.public_host = host
        print(f"\nLink: https://{host}\nUser: vinorm\nPassword: {password}\n"
              "Chỉ gửi riêng cho người xem. Nhấn Ctrl+C để ngừng chia sẻ.", flush=True)
        server.timeout = 1
        try:
            while proc.poll() is None:
                server.handle_request()
        except KeyboardInterrupt:
            return
        raise SystemExit("Cloudflare Tunnel stopped. Run share.py for a new link.")


if __name__ == "__main__":
    main()
