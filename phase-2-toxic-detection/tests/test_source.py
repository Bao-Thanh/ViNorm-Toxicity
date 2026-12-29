import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import phobert_source as src


class TestSource(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.local = self.folder / "local"
        self.local.mkdir()
        (self.local / ".gitkeep").touch()
        local = patch.object(src, "LOCAL", self.local)
        local.start()
        self.addCleanup(local.stop)
        hub = patch.object(src, "snapshot_download")
        self.hub = hub.start()
        self.addCleanup(hub.stop)

    def test_cache_no_network(self):
        for name in src.FILES:
            (self.folder / name).touch()
        self.hub.return_value = str(self.folder)
        self.assertEqual(src.source(), str(self.folder))
        self.hub.assert_called_once_with(src.HUB, local_files_only=True)

    def test_partial_manual(self):
        (self.local / "config.json").touch()
        with self.assertRaisesRegex(SystemExit, "vocab.txt"):
            src.source()
        self.hub.assert_not_called()

    def test_ssl_fallback(self):
        self.hub.side_effect = [src.LocalEntryNotFoundError("empty"), src.SSLError("TLS")]
        with self.assertRaisesRegex(SystemExit, "certificate.*pytorch_model.bin"):
            src.source()

    def test_download(self):
        for name in src.FILES:
            (self.folder / name).touch()
        self.hub.side_effect = [src.LocalEntryNotFoundError("empty"), str(self.folder)]
        self.assertEqual(src.source(), str(self.folder))
        self.assertEqual(self.hub.call_args.kwargs["allow_patterns"], list(src.FILES))
