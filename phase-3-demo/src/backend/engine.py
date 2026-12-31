"""Reuse the original normalization and classification paths, including the dev threshold."""
from pathlib import Path
import threading
from time import perf_counter

from normalize import load_normalizer
from learned_hybrid import checkpoint_version

ROOT = Path(__file__).resolve().parents[3]
FIRST = ROOT / "phase-1-normalization" / "checkpoints"
SECOND = ROOT / "phase-2-toxic-detection" / "checkpoints"
FILES = {
    "E0": (),
    "E4": (),
    "E5": ("dictionary.json", "language_model.json", "config.json"),
    "E1": ("dictionary.json",),
    "E2": ("model.safetensors", "config.json", "dict.txt", "sentencepiece.bpe.model"),
    "E3": ("config.json", "model.safetensors"),
    "PhoBERT": ("selection.json", "model.safetensors", "config.json", "vocab.txt", "bpe.codes"),
}


def problem(name):
    if name in ("E0", "E4"):
        return None
    path = SECOND / "phobert" if name == "PhoBERT" else FIRST / name
    if path.with_suffix(".incomplete").exists():
        return "Huấn luyện chưa hoàn tất"
    missing = [f for f in FILES[name] if not (path / f).is_file()]
    return "Thiếu " + ", ".join(missing) if missing else None


def elapsed(start):
    return round((perf_counter() - start) * 1000, 2)


class Engine:
    def __init__(self, device="auto"):
        self.device = device
        self.lock = threading.Lock()
        self.detector = None
        self.models = {}

    def status(self):
        return {"device": self.device, "e5_version": checkpoint_version(FIRST / "E5"), "issues": {m: problem(m) for m in FILES}}

    def resolve_device(self):
        if self.device == "auto":
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    def classifier(self):
        if self.detector is None:
            from detector import Detector
            self.detector = Detector(self.resolve_device())
        return self.detector

    def normalizer(self, method):
        if method not in self.models:
            device = self.resolve_device() if method in ("E2", "E3") else "cpu"
            self.models[method] = load_normalizer(method, root=FIRST, device=device)
        return self.models[method]

    def analyze(self, texts, methods):
        with self.lock:
            start = perf_counter()
            errors, timing = {}, {}
            items = [{"id": i, "original": t, "outputs": {}} for i, t in enumerate(texts, 1)]
            detector = None
            try:
                issue = problem("PhoBERT")
                if issue:
                    raise RuntimeError(issue)
                detector = self.classifier()
            except Exception as exc:
                errors["PhoBERT"] = str(exc)
            setup = {"PhoBERT": elapsed(start)}
            for method in methods:
                tick = perf_counter()
                try:
                    issue = problem(method)
                    if issue:
                        raise RuntimeError(issue)
                    normalizer = self.normalizer(method)
                    setup[method] = elapsed(tick)
                    tick = perf_counter()
                    normalized = normalizer.batch(texts)
                    if len(normalized) != len(texts) or not all(isinstance(t, str) for t in normalized):
                        raise ValueError("Số câu chuẩn hóa không khớp")
                    outputs = [dict(text=t, prediction=None, probability=None) for t in normalized]
                    if detector is not None:
                        try:
                            predictions = detector.predict(normalized, batch_size=4)
                            if len(predictions) != len(texts):
                                raise ValueError("Số dự đoán không khớp")
                            outputs = predictions
                        except Exception as exc:
                            errors[method] = f"Không phân loại được: {exc}"
                    for item, output in zip(items, outputs, strict=True):
                        item["outputs"][method] = output
                    timing[method] = elapsed(tick)
                except Exception as exc:
                    errors[method] = str(exc)
            return {"items": items, "setup_ms": setup, "errors": errors, "ms": timing, "total_ms": elapsed(start),
                    "device": self.device, "threshold": detector.config["threshold"] if detector else None,
                    "max_length": detector.config["max_length"] if detector else None}
