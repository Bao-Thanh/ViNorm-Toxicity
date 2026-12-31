import unittest
from test_demo import engine, post, running
from vinorm import Normalizer
from unittest.mock import patch


class Hybrid(unittest.TestCase):
    def test_phrases(self):
        examples = {
            "nhin nhu cc": "nhìn như con cặc",
            "Nhin  nhu cc!": "Nhìn  như con cặc!",
            "trong nhu vay": "trông như vậy",
            "nhin nhu cau": "nhìn nhu cầu",
            "nhu cau": "nhu cầu",
            "ko hieu": "không hiểu",
            "nguuu qua": "ngu quá",
            "nhin nhu cc email": "nhìn như cc email",
        }
        self.assertEqual(Normalizer("E4").batch(examples), list(examples.values()))

    def test_preserve(self):
        for text in ["nhu cầu", "150 cc", "CC email", "cc", "ko@example.org",
                     "https://example.org/ko", "#ko @ko", "nhịn nhu", "nhìn như CC",
                     "nhìn như\ncc", "nhin, nhu cc", "nhìn như cc 150"]:
            self.assertEqual(Normalizer("E4")(text), text)

    def test_demo(self):
        with patch.object(engine, "SECOND", engine.ROOT / "no-model"), running(engine.Engine()) as url:
            info = post(url, {"text":"nhin nhu cc","methods":["E4"]})
            result = info["items"][0]["outputs"]
            self.assertEqual(result["E0"]["text"], "nhin nhu cc")
            self.assertEqual(result["E4"]["text"], "nhìn như con cặc")
            self.assertIsNone(result["E4"]["prediction"])
