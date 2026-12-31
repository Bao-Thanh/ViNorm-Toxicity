import unittest
from unittest.mock import patch
from test_demo import engine, parse, running, post


class Impact(unittest.TestCase):
    def test_labels(self):
        with self.assertRaises(ValueError):
            parse({"csv":"content,label\nx,2"})
        with self.assertRaises(ValueError):
            parse({"csv":"content,label,Label\nx,0,1"})
        _, _, labels = parse({"csv":"content;label\na;1\nb;0\nc;"}, include_labels=True)
        self.assertEqual(labels, [1, 0, None])

    def test_setup_and_labels(self):
        service = engine.Engine("cpu")
        with patch.object(engine, "problem", return_value=None), \
             patch.object(service, "classifier") as detector, \
             patch.object(service, "normalizer") as normalizer, running(service) as url:
            detector.return_value.config = dict(threshold=.4, max_length=128)
            detector.return_value.predict.return_value = [dict(text="a", prediction=0, probability=.1)]
            normalizer.return_value.batch.return_value = ["a"]
            data = post(url, {"csv":"content,label\na,1", "methods":["E0"]})
            self.assertEqual(data["items"][0]["truth"], 1)
            self.assertEqual(set(data["setup_ms"]), {"PhoBERT","E0"})
            self.assertEqual(data["errors"], {})
