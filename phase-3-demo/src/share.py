"""Start a temporary public HTTPS demo from the checkpoint machine."""
from contextlib import contextmanager
from http.client import HTTPSConnection, HTTPException
import json
import socket
import ssl
import time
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
import tempfile

import app  # Configure the Phase 1 and Phase 2 import paths.
from backend.server import Handler

LINK = re.compile(r"https://([a-z0-9-]+\.trycloudflare\.com)(?=[\s/|]|$)")


PAGES_ORIGIN = "https://bao-thanh.github.io"
PAGES_URL = PAGES_ORIGIN + "/ViNorm-Toxicity/"
PAGES_REPO = "https://github.com/Bao-Thanh/ViNorm-Toxicity.git"


def publish_session(host, instance):
    """Update only the launcher branch, using Git's existing credential helper."""
    if not LINK.fullmatch("https://" + host) or not re.fullmatch("[a-f0-9]{32}", instance):
        raise ValueError("Invalid tunnel session")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        def git(*args):
            subprocess.run(["git", *args], cwd=tmp, check=True, timeout=60,
                           env=dict(os.environ, GIT_TERMINAL_PROMPT="0"))

        git("clone", "--quiet", "--depth=1", "--branch", "gh-pages", PAGES_REPO, ".")
        target = Path(tmp) / "session.json"
        if target.is_symlink() or not target.is_file():
            raise ValueError("Missing session.json on gh-pages")
        target.write_text(json.dumps(dict(host=host, instance=instance)) + "\n", encoding="utf8")
        git("add", "--", "session.json")
        git("-c", "user.name=ViNorm Demo", "-c", "user.email=vinorm-demo@users.noreply.github.com",
            "commit", "--quiet", "-m", "Update ViNorm demo session", "--", "session.json")
        git("push", "--quiet", "origin", "HEAD:refs/heads/gh-pages")


class ShareHandler(Handler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def trusted(self):
        host = self.server.public_host
        return (bool(host) and self.headers.get("Host") == host
                and self.headers.get("X-Forwarded-Proto") == "https"
                and self.headers.get("Origin", "https://" + host) == "https://" + host)

    def do_GET(self):
        if self.path != "/api/session":
            return super().do_GET()
        if (not self.server.public_host or self.headers.get("Host") != self.server.public_host
                or self.headers.get("X-Forwarded-Proto") != "https"
                or self.headers.get("Origin") != PAGES_ORIGIN):
            return self.send({}, 403)
        self.send({"instance": self.server.instance})

    def send_response(self, code, message=None):
        super().send_response(code, message)
        if code == 200 and self.path == "/api/session":
            self.send_header("Access-Control-Allow-Origin", PAGES_ORIGIN)
        if code == 200 and self.path == "/api/status":
            self.send_header("X-ViNorm-Instance", self.server.instance)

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


def share_server(engine):
    server = ThreadingHTTPServer(("127.0.0.1", 0), ShareHandler)
    server.engine = engine
    server.public_host = None
    server.instance = secrets.token_hex(16)
    server.slot = threading.Lock()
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


DNS_PENDING = "DNS chưa phân giải được tên miền"


def probe(host, instance):
    """Verify the public status endpoint belongs to this server instance."""
    connection = HTTPSConnection(host, timeout=5)
    try:
        connection.request("GET", "/api/status", headers={"Cache-Control": "no-cache"})
        response = connection.getresponse()
        if response.status == 200 and response.getheader("X-ViNorm-Instance") == instance:
            return None
        return f"HTTP {response.status} chưa xác nhận được ViNorm"
    except socket.gaierror:
        return DNS_PENDING
    except ssl.SSLError:
        return "Không xác minh được kết nối TLS"
    except (OSError, HTTPException) as exc:
        return f"Chưa kết nối được ({type(exc).__name__})"
    finally:
        connection.close()


def wait_ready(host, instance, proc, seconds=45):
    """True: verified. None: only DNS failures. False: other failure or exit."""
    start = time.monotonic()
    deadline = start + seconds
    only_dns = True
    last = None
    while proc.poll() is None:
        issue = probe(host, instance)
        if not issue:
            return True
        if issue != last:
            print(f"{issue}. Đang chờ…", flush=True)
            last = issue
        only_dns = only_dns and issue == DNS_PENDING
        now = time.monotonic()
        if only_dns and now >= min(start + 9, deadline):
            return None
        remaining = deadline - now
        if remaining <= 0:
            return False
        time.sleep(min(3, remaining))
    return False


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
    result = engine.analyze(["Mình ko mua."], ["E0", "E1", "E2", "E3", "E4", "E5"])
    if result["items"][0]["outputs"].get("E0", {}).get("prediction") is None:
        raise SystemExit(f"Không thể phân loại. {result['errors']}")
    for name, error in result["errors"].items():
        print(f"{name} chưa sẵn sàng: {error}")
    with share_server(engine) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            for attempt in (1, 2):
                with tunnel(binary, server.server_port) as (host, proc):
                    server.public_host = host
                    print(f"Đang kiểm tra DNS và HTTPS ({attempt}/2): {host}", flush=True)
                    ready = wait_ready(host, server.instance, proc)
                    if proc.poll() is not None:
                        raise SystemExit("Cloudflared đã dừng. Hãy xem lỗi kết nối phía trên.")
                    if ready is False and attempt == 1:
                        print("Chưa xác nhận được link đầu. Đang tạo đường hầm mới.", flush=True)
                        server.public_host = None
                        continue
                    if ready is False:
                        print("CHƯA XÁC MINH HTTPS. Không cập nhật Pages. Kiểm tra lại đường hầm.")
                    else:
                        if ready is None:
                            print("DNS máy này chưa phân giải được. Giữ đường hầm hiện tại. "
                                  "Trang GitHub Pages sẽ kiểm tra mã phiên qua HTTPS trước khi chuyển hướng. "
                                  "Hãy thử link cố định bằng 4G/5G.")
                        else:
                            print("Đã xác nhận kết nối HTTPS tới ViNorm.")
                        print("Đang cập nhật GitHub Pages…", flush=True)
                        try:
                            publish_session(host, server.instance)
                        except (OSError, subprocess.SubprocessError, ValueError) as exc:
                            print(f"Chưa cập nhật được Pages ({exc}). Kiểm tra Git và quyền push nhánh gh-pages.")
                        else:
                            print(f"Link cố định: {PAGES_URL} (GitHub có thể cần vài phút để cập nhật).")
                    print(f"Link: https://{host}\nAi có link đều có thể phân tích bình luận mà không cần đăng nhập.\n"
                          "Nhấn Ctrl+C để ngừng chia sẻ.", flush=True)
                    while proc.poll() is None:
                        time.sleep(1)
                    raise SystemExit("Đường hầm đã dừng. Link này không còn sử dụng được.")
        except KeyboardInterrupt:
            return
        finally:
            server.shutdown()
            worker.join()


if __name__ == "__main__":
    main()
