import io
import json
import shutil
import subprocess
import tempfile
from unittest.mock import patch
from pathlib import Path
from queue import Queue
import sys
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from share import share_server, watch, portable, find_cloudflared


class Fake:
    def analyze(self, texts, methods):
        return {"items": texts, "errors": {"E2": "/private/path"}}

    def status(self):
        return {"device": "cpu"}


class TestShare(unittest.TestCase):
    def test_portable(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            folder = base / "cloudflared"
            folder.mkdir()
            downloads = base / "Downloads"
            downloads.mkdir()
            with self.assertRaisesRegex(SystemExit, "https://developers.cloudflare.com"):
                portable(folder, downloads)
            name = "cloudflared-windows-amd64.exe"
            (downloads / name).touch()
            with self.assertRaisesRegex(SystemExit, "Downloads"):
                portable(folder, downloads)
            for filename in (name, "cloudflared.exe", "cloudflared.exe.exe"):
                path = folder / filename
                path.touch()
                self.assertEqual(portable(folder, downloads), str(path))
                with patch.dict("os.environ", {"CLOUDFLARED_EXE": str(path)}):
                    self.assertEqual(find_cloudflared(), str(path))
                path.unlink()

    def test_tunnel_output(self):
        events = Queue()
        watch(io.StringIO("INFO | https://test-link.trycloudflare.com   | \n"), events)
        self.assertEqual(events.get_nowait(), "test-link.trycloudflare.com")

    @unittest.skipUnless(shutil.which("git"), "needs git")
    def test_publish_session(self):
        import share
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            def git(*args):
                return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()
            git("init", "-q", "-b", "gh-pages")
            (repo / "session.json").write_text("{}")
            (repo / "index.html").write_text("launcher")
            git("add", ".")
            git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "init")
            git("switch", "-qc", "main")
            original = git("rev-parse", "HEAD")
            with patch.object(share, "PAGES_REPO", repo.as_uri()):
                with self.assertRaises(ValueError):
                    share.publish_session("other.example", "a"*32)
                for token in ("a"*32, "b"*32):
                    share.publish_session("demo.trycloudflare.com", token)
                    self.assertEqual(json.loads(git("show", "gh-pages:session.json")),
                                     {"host": "demo.trycloudflare.com", "instance": token})
            self.assertEqual(git("rev-parse", "main"), original)
            self.assertEqual(git("diff", "--name-only", "main", "gh-pages"), "session.json")

    def test_access(self):
        with share_server(Fake()) as server:
            server.public_host = "test-link.trycloudflare.com"
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                headers = {"Host": server.public_host, "X-Forwarded-Proto": "https"}
                with urlopen(Request(url+"/api/status", headers=headers), timeout=3) as res:
                    self.assertEqual(res.status, 200)
                    self.assertEqual(res.headers["X-ViNorm-Instance"], server.instance)
                    self.assertIsNone(res.headers.get("WWW-Authenticate"))
                for override in ({"Host":"wrong"}, {"Origin":"https://other.com"},
                                 {"X-Forwarded-Proto":"http"}):
                    with self.assertRaises(HTTPError) as err:
                        urlopen(Request(url+"/api/status", headers=headers | override),timeout=3)
                    self.assertEqual(err.exception.code, 403)
                with urlopen(Request(url+"/", headers=headers),timeout=3) as res:
                    self.assertIn(b"ViNorm", res.read())
                pages = headers | {"Origin": "https://bao-thanh.github.io"}
                with urlopen(Request(url+"/api/session", headers=pages), timeout=3) as res:
                    self.assertEqual(json.load(res), {"instance": server.instance})
                    self.assertEqual(res.headers["Access-Control-Allow-Origin"], pages["Origin"])
                with self.assertRaises(HTTPError) as err:
                    urlopen(Request(url+"/api/status", headers=pages), timeout=3)
                self.assertEqual(err.exception.code, 403)
                headers.update({"Content-Type":"application/json", "Origin":"https://"+server.public_host})
                req = Request(url+"/api/analyze", b'{"text":"hello"}', headers)
                with server.slot, self.assertRaises(HTTPError) as busy:
                    urlopen(req, timeout=3)
                self.assertEqual(busy.exception.code, 429)
                with urlopen(req,timeout=3) as res:
                    data = res.read()
                    self.assertIn(b"hello",data)
                    self.assertNotIn(b"private",data)
            finally:
                server.shutdown()
                thread.join()


class TestReadiness(unittest.TestCase):
    def test_dns_only_defers_to_browser(self):
        import share
        from unittest.mock import Mock
        proc = Mock()
        proc.poll.return_value = None
        with patch("share.probe", return_value=share.DNS_PENDING):
            self.assertIsNone(share.wait_ready("test.invalid", "abc", proc, seconds=0))
        with (patch("share.probe", side_effect=["TLS", share.DNS_PENDING]),
              patch("share.time.monotonic", side_effect=[0, 1, 46]),
              patch("share.time.sleep")):
            self.assertIs(share.wait_ready("test.invalid", "abc", proc), False)

    def test_share_with_local_dns_failure(self):
        import share
        from unittest.mock import Mock
        from contextlib import nullcontext
        proc = Mock()
        proc.poll.return_value = None
        host = "demo.trycloudflare.com"
        engine = Mock()
        engine.status.return_value = {"issues": {"PhoBERT": None}}
        engine.analyze.return_value = {"items": [{"outputs": {"E0": {"prediction": 0}}}], "errors": {}}
        with (patch("vinorm_runtime.use_project_python"), patch("share.find_cloudflared"),
              patch("backend.engine.Engine", return_value=engine),
              patch("share.tunnel", return_value=nullcontext((host, proc))) as tunnel,
              patch("share.wait_ready", return_value=None),
              patch("share.publish_session") as publish,
              patch("share.time.sleep", side_effect=KeyboardInterrupt)):
            share.main()
            tunnel.assert_called_once()
            publish.assert_called_once()
            self.assertEqual(publish.call_args.args[0], host)
            self.assertRegex(publish.call_args.args[1], "^[a-f0-9]{32}$")

    def test_dns_then_ok(self):
        from unittest.mock import Mock
        import socket
        from share import wait_ready
        proc = Mock()
        proc.poll.return_value = None
        with patch("share.HTTPSConnection") as factory, patch("share.time.sleep"):
            client = factory.return_value
            client.request.side_effect = [socket.gaierror("NXDOMAIN"), None]
            response = client.getresponse.return_value
            response.status = 200
            response.getheader.side_effect = {"X-ViNorm-Instance": "abc"}.get
            self.assertTrue(wait_ready("test.invalid", "abc", proc))
            self.assertEqual(client.request.call_count, 2)
            self.assertNotIn("Authorization", client.request.call_args.kwargs["headers"])

    def test_wrong_tunnel_and_timeout(self):
        from unittest.mock import Mock
        from share import wait_ready
        proc = Mock()
        proc.poll.return_value = None
        with patch("share.HTTPSConnection") as factory:
            response = factory.return_value.getresponse.return_value
            response.status = 200
            response.getheader.return_value = "other"
            self.assertIs(wait_ready("test.invalid", "abc", proc, seconds=0), False)
            response.status = 502
            self.assertIs(wait_ready("test.invalid", "abc", proc, seconds=0), False)
