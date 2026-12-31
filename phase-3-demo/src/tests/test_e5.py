"""Offline E5 tests with synthetic training pairs. No model downloads."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_demo import engine, post, running
from learned_hybrid import fit
from normalize import load_normalizer


def pair(src, dst):
    return dict(original=src, normalized=dst)


class LearnedHybrid(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        train = [pair("sp tốt", "sản phẩm tốt"),
                 pair("ngành sp", "ngành sư phạm"),
                 pair("chất lượng tốt quá", "chất lượng tốt quá"),
                 pair("xe ko chạy", "xe không chạy"),
                 pair("cc", "con cặc")] * 4
        fit(train, [pair("sp tốt!", "sản phẩm tốt!"),
                    pair("chỉdev", "từrieng")], self.root / "E5")
        self.predict = load_normalizer("E5", root=self.root)

    def test_ambiguity_and_diacritics(self):
        self.assertEqual(self.predict("sp tốt!"), "sản phẩm tốt!")
        self.assertEqual(self.predict("ngành sp"), "ngành sư phạm")
        self.assertEqual(self.predict("sp"), "sp")
        self.assertEqual(self.predict("chat luong tot qua"), "chất lượng tốt quá")
        self.assertEqual(self.predict("xe  ko chạy!"), "xe  không chạy!")

    def test_protected(self):
        for text in ("150 cc", "CC email", "5cc", "không", "ko@example.org",
                     "#ko @ko", "https://test.vn/ko", "chỉdev", "SP"):
            self.assertEqual(self.predict(text), text)
        for name in ("dictionary", "language_model"):
            data = (self.root / "E5" / (name+".json")).read_text(encoding="utf8")
            self.assertNotIn("từrieng", data)

    def test_demo(self):
        with patch.object(engine, "FIRST", self.root), patch.object(engine, "SECOND", self.root), running(engine.Engine()) as url:
            response = post(url, {"methods":["E5"], "csv":"content,label\nsp tốt,0"})
            row = response["items"][0]
            self.assertEqual(row["outputs"]["E0"]["text"], "sp tốt")
            self.assertEqual(row["outputs"]["E5"]["text"], "sản phẩm tốt")
            self.assertEqual(row["truth"], 0)
            self.assertEqual(set(response["errors"]), {"PhoBERT"})

    def test_v2_guardrails(self):
        import unicodedata
        from learned_hybrid import nfc
        cases = [("v","vậy"), ("m","mày"), ("n","nó"), ("thanh","thành"),
                 ("ngu","ngủ"), ("ng","người"), ("ma","mà"), ("a","anh")]
        fit([pair(s,d) for s,d in cases]*8, [pair("v","vậy")], self.root / "E5")
        predict = load_normalizer("E5", root=self.root)
        for text in (":v :V :D", "m.n", "bạn Thanh", "ngu quá", "xe 150 cc",
                     "Thằng mặt", "khỏe mạnh để", "lắm", "mày", "mà", "mà\u0300"):
            decomposed = unicodedata.normalize("NFD", text)
            self.assertEqual(predict(decomposed), nfc(text))
        self.assertEqual(predict("v"), "vậy")

    def test_accent_candidates_compete(self):
        train = [pair("nhin", "nhiên"), pair("nhìn như", "nhìn như")]*6
        fit(train, [pair("nhin nhu", "nhìn như")], self.root / "E5")
        predict = load_normalizer("E5", root=self.root)
        self.assertEqual(predict("nhin nhu"), "nhìn như")

    def test_legacy_checkpoint(self):
        path = self.root / "E5/config.json"
        cfg = json.loads(path.read_text())
        self.assertEqual(cfg["version"],2)
        cfg["version"] = 1
        cfg["threshold"] = 0.75  # Selected by v1 for this fixture.
        path.write_text(json.dumps(cfg))
        self.assertEqual(load_normalizer("E5",root=self.root)("sp tốt"),"sản phẩm tốt")
