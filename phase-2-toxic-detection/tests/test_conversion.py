import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from transformers import RobertaConfig, RobertaForMaskedLM, AutoModelForSequenceClassification

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from convert_phobert import convert


class Conversion(unittest.TestCase):
    def test_legacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            model = RobertaForMaskedLM(RobertaConfig(vocab_size=32, hidden_size=8,
                num_attention_heads=2, intermediate_size=16, num_hidden_layers=1))
            model.config.save_pretrained(folder)
            binary = folder / "pytorch_model.bin"
            torch.save(model.state_dict(), binary, _use_new_zipfile_serialization=False)
            original = binary.read_bytes()
            try:
                torch.load(binary, weights_only=True, map_location="cpu")
            except Exception as exc:
                if "weights_only=True" in str(exc) and "zipfile" in str(exc):
                    self.skipTest("Run the legacy test in the torch 2.7.1 converter environment")
                raise
            convert(folder)
            self.assertEqual(binary.read_bytes(), original)
            self.assertRaises(FileExistsError, convert, folder)
            classifier = AutoModelForSequenceClassification.from_pretrained(
                folder, local_files_only=True, use_safetensors=True, weights_only=True)
            for name, param in model.roberta.state_dict().items():
                self.assertTrue(torch.equal(param, classifier.roberta.state_dict()[name]))

    def test_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "config.json").write_text(json.dumps({"model_type": "roberta"}))
            torch.save({"other": torch.zeros(1)}, folder / "pytorch_model.bin")
            self.assertRaises(ValueError, convert, folder)
            self.assertFalse((folder / "model.safetensors").exists())

    def test_encoder_layouts(self):
        from transformers import RobertaModel
        cfg = RobertaConfig(vocab_size=32, hidden_size=8, num_attention_heads=2,
                            intermediate_size=16, num_hidden_layers=2, type_vocab_size=1)
        base = RobertaModel(cfg)
        state = base.state_dict()
        for prefix, wrapper in [("", None), ("module.roberta.", "state_dict"),
                                ("model.", "model_state_dict"), ("bert.", "model")]:
            with self.subTest(prefix=prefix), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                cfg.save_pretrained(folder)
                data = {prefix + k: v for k, v in state.items()}
                data["metadata"] = {"epoch": 1}
                torch.save({wrapper: data} if wrapper else data, folder / "pytorch_model.bin")
                convert(folder)
                classifier, info = AutoModelForSequenceClassification.from_pretrained(
                    folder, local_files_only=True, use_safetensors=True, weights_only=True,
                    output_loading_info=True)
                self.assertTrue(all(k.startswith("classifier.") for k in info["missing_keys"]))
                for k, v in classifier.roberta.state_dict().items():
                    self.assertTrue(torch.equal(v, state[k]), k)

    def test_incomplete_encoder(self):
        from convert_phobert import encoder_weights
        cfg = RobertaConfig(vocab_size=32, hidden_size=8, num_attention_heads=2,
                            intermediate_size=16, num_hidden_layers=1)
        state = RobertaForMaskedLM(cfg).state_dict()
        key = "roberta.encoder.layer.0.attention.self.query.weight"
        state[key] = torch.zeros(8, 7)
        with self.assertRaisesRegex(ValueError, "expected .* got"):
            encoder_weights(state, cfg.to_dict())
        del state[key]
        with self.assertRaisesRegex(ValueError, "Missing or invalid"):
            encoder_weights(state, cfg.to_dict())
        with self.assertRaisesRegex(ValueError, "2 encoder prefixes"):
            encoder_weights({"model": state, "state_dict": state}, cfg.to_dict())
