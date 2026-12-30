import io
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

    def test_access(self):
        with share_server(Fake(), "secret") as server:
            server.public_host = "test-link.trycloudflare.com"
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                headers = {"Host": server.public_host, "X-Forwarded-Proto": "https",
                           "Authorization": server.authorization.decode()}
                for override, expected in [({"Host":"wrong"},403), ({"Origin":"https://other.com"},403),
                                           ({"X-Forwarded-Proto":"http"},403), ({"Authorization":""},401),
                                           ({"Authorization":"Basic wrong"},401)]:
                    with self.assertRaises(HTTPError) as err:
                        urlopen(Request(url+"/api/status", headers=headers | override),timeout=3)
                    self.assertEqual(err.exception.code, expected)
                with urlopen(Request(url+"/", headers=headers),timeout=3) as res:
                    self.assertIn(b"ViNorm", res.read())
                headers.update({"Content-Type":"application/json", "Origin":"https://"+server.public_host})
                req = Request(url+"/api/analyze", b'{"text":"hello"}', headers)
                with urlopen(req,timeout=3) as res:
                    data = res.read()
                    self.assertIn(b"hello",data)
                    self.assertNotIn(b"private",data)
            finally:
                server.shutdown()
                thread.join()


class TestReadiness(unittest.TestCase):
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
            response.status = 401
            response.getheader.side_effect = {"X-ViNorm-Instance": "abc",
                "WWW-Authenticate": 'Basic realm="ViNorm"'}.get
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
            response.status = 401
            response.getheader.return_value = "other"
            self.assertFalse(wait_ready("test.invalid", "abc", proc, seconds=0))
            response.status = 502
            self.assertFalse(wait_ready("test.invalid", "abc", proc, seconds=0))
