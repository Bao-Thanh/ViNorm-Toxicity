"""HTTP tests with temporary fixtures. No network outside loopback or real data."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen
from urllib.error import HTTPError

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import app  # Adds Phase 1 and 2 source paths.
from backend import engine
from backend.server import serve, parse


@contextmanager
def running(service):
    with serve(service, 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


def post(url, payload, **headers):
    request = Request(url + "/api/analyze", json.dumps(payload).encode(),
                      {"Content-Type": "application/json", **headers})
    with urlopen(request, timeout=90) as response:
        return json.load(response)


def fixtures(root):
    import torch
    import sentencepiece as spm
    from transformers import (PhobertTokenizer, RobertaConfig, RobertaForSequenceClassification, MBartConfig,
                              MBartForConditionalGeneration, BartphoTokenizer)
    from context_model import Selector, save_model

    torch.manual_seed(42)
    first, second = root / "first", root / "second"
    for folder in [first / m for m in ("E1", "E2", "E3")] + [second / "phobert"]:
        folder.mkdir(parents=True)
    (first / "E1/dictionary.json").write_text('{"rules":{"ko":"không"}}', encoding="utf8")
    from learned_hybrid import fit
    pair = dict(original="mình ko mua", normalized="mình không mua")
    fit([pair]*3, [pair], first / "E5")
    e3 = first / "E3"
    (e3 / "config.json").write_text('{"vocab":{},"options":{}}', encoding="utf8")
    save_model(Selector(2), str(e3 / "model.safetensors"))
    e2 = first / "E2"
    spm.SentencePieceTrainer.train(sentence_iterator=iter(["mình ko mua", "mình không mua"]),
        model_prefix=str(e2 / "sentencepiece.bpe"), vocab_size=32, hard_vocab_limit=False, minloglevel=2)
    vocab = (e2 / "sentencepiece.bpe.vocab").read_text(encoding="utf8").splitlines()
    (e2 / "dict.txt").write_text("\n".join(vocab[3:]), encoding="utf8")
    tok = BartphoTokenizer(str(e2 / "sentencepiece.bpe.model"), str(e2 / "dict.txt"))
    tok.save_pretrained(e2)
    config = MBartConfig(vocab_size=len(tok), d_model=16, encoder_layers=1, decoder_layers=1,
                         encoder_attention_heads=1, decoder_attention_heads=1, encoder_ffn_dim=32,
                         decoder_ffn_dim=32, max_position_embeddings=128)
    MBartForConditionalGeneration(config).save_pretrained(e2)
    folder = second / "phobert"
    (folder / "vocab.txt").write_text("a 10\nb 8\n", encoding="utf8")
    (folder / "bpe.codes").write_text("", encoding="utf8")
    (folder / "selection.json").write_text('{"max_length":64,"threshold":0.65}', encoding="utf8")
    PhobertTokenizer(str(folder / "vocab.txt"), str(folder / "bpe.codes")).save_pretrained(str(folder))
    cfg = RobertaConfig(vocab_size=16, hidden_size=16, intermediate_size=32, num_attention_heads=2,
                        num_hidden_layers=1, max_position_embeddings=258)
    RobertaForSequenceClassification(cfg).save_pretrained(folder)
    return first, second


class Demo(unittest.TestCase):
    def test_parse(self):
        texts, methods = parse({"csv": '\ufeffid;content\n1;"mình, ko"\n2;"x\ny"', "methods": ["E1","E1"]})
        self.assertEqual(texts, ["mình, ko", "x\ny"])
        self.assertEqual(methods, ["E0", "E1"])
        for data in [{}, {"text": " "}, {"text": "a"*1001}, {"csv": "foo\nx"},
                     {"text": "z", "methods": ["E9"]}, {"csv": "text\n" + "x\n"*101}]:
            self.assertRaises(ValueError, parse, data)

    def test_partial_and_security(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp)
            (first / "E1").mkdir()
            (first / "E1/dictionary.json").write_text('{"rules":{"ko":"không"}}', encoding="utf8")
            with patch.object(engine, "FIRST", first), patch.object(engine, "SECOND", first), running(engine.Engine()) as url:
                data = post(url, {"csv": "content\nmình ko mua\nchào"})
                self.assertEqual(set(data["errors"]), {"E2", "E3", "E5", "PhoBERT"})
                self.assertEqual(data["items"][0]["outputs"]["E1"]["text"], "mình không mua")
                self.assertIsNone(data["items"][0]["outputs"]["E1"]["prediction"])
                self.assertEqual(data["items"][1]["original"], "chào")
                for headers, code in [({"Origin":"https://example.org"},403), ({},400)]:
                    with self.assertRaises(HTTPError) as ctx:
                        post(url, {"text": ""}, **headers)
                    self.assertEqual(ctx.exception.code, code)
                with urlopen(url + "/") as r:
                    self.assertIn("Kiểm duyệt", r.read().decode())

    def test_against_models(self):
        import detector
        from normalize import load_normalizer
        with tempfile.TemporaryDirectory() as tmp:
            first, second = fixtures(Path(tmp))
            with (patch.object(engine, "FIRST", first), patch.object(engine, "SECOND", second),
                  patch.object(detector, "MODEL", second / "phobert"),
                  patch.object(detector, "MARKER", second / "phobert.incomplete"),
                  running(engine.Engine("cpu")) as url):
                data = post(url, {"text": "mình ko mua"})
                self.assertEqual(data["errors"], {})
                self.assertEqual(data["threshold"], .65)
                reference = detector.Detector("cpu")
                for m in ("E0","E1","E2","E3","E4","E5"):
                    text = load_normalizer(m, root=first)("mình ko mua")
                    self.assertEqual(reference.predict([text], 4)[0], data["items"][0]["outputs"][m])
                (first / "E2.incomplete").touch()
                partial = post(url, {"csv":"text\nmình ko mua\nchào"})
                self.assertEqual(set(partial["errors"]), {"E2"})
                self.assertEqual(len(partial["items"]), 2)
                self.assertEqual(set(partial["items"][0]["outputs"]), {"E0","E1","E3","E4","E5"})


if __name__ == "__main__":
    unittest.main()
