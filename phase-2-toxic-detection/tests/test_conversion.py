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
