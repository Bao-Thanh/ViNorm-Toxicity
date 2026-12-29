"""One-time local conversion for the official legacy VinAI PhoBERT weights."""
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import venv

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "pretrained" / "phobert-base"


def convert(folder):
    import torch
    from safetensors.torch import save_file, safe_open

    target = folder / "model.safetensors"
    if target.exists():
        raise FileExistsError(target)
    config = json.loads((folder / "config.json").read_text(encoding="utf8"))
    if config.get("model_type") != "roberta":
        raise ValueError("Expected PhoBERT (roberta) config.json. Check your VinAI download.")
    try:
        weights = torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, EOFError, OSError, ValueError) as exc:
        raise SystemExit(f"Cannot read weights with torch {torch.__version__}: {exc}. "
                         "Verify pytorch_model.bin from vinai/phobert-base.") from None
    key = "roberta.embeddings.word_embeddings.weight"
    if not isinstance(weights, dict) or key not in weights or not all(
            isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in weights.items()):
        raise ValueError("Expected a PhoBERT state dictionary")
    if tuple(weights[key].shape) != (config["vocab_size"], config["hidden_size"]):
        raise ValueError("Embedding size does not match config.json")
    # The MLM head can share storage with embeddings. Keep both tensor names.
    seen = set()
    tensors = {}
    for name, tensor in weights.items():
        ptr = tensor.untyped_storage().data_ptr()
        tensors[name] = tensor.contiguous() if ptr not in seen else tensor.clone().contiguous()
        seen.add(ptr)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        pending = Path(tmp) / target.name
        save_file(tensors, str(pending), metadata={"format": "pt"})
        with safe_open(str(pending), framework="pt", device="cpu") as reader:
            if set(reader.keys()) != set(tensors):
                raise ValueError("Incomplete export")
            for name, tensor in tensors.items():
                if not torch.equal(reader.get_tensor(name), tensor):
                    raise ValueError(f"Conversion mismatch: {name}")
        if target.exists():
            raise FileExistsError(target)
        pending.rename(target)
    print("Saved model.safetensors. Run src/train.py now.")


def main():
    if (LOCAL / "model.safetensors").is_file():
        print("model.safetensors already exists. No changes.")
        return
    if not (LOCAL / "pytorch_model.bin").is_file():
        raise SystemExit("Place the official vinai/phobert-base pytorch_model.bin in pretrained/phobert-base first.")
    if sys.argv[1:] == ["--worker"]:
        convert(LOCAL)
        return
    print("Setting up isolated CPU converter (torch 2.7.1). Original .venv unchanged.", flush=True)
    env = ROOT / ".phobert-converter"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        venv.EnvBuilder(with_pip=True).create(env)
    subprocess.run([str(python), "-m", "pip", "install", "--only-binary=:all:",
                    "torch==2.7.1", "safetensors>=0.5,<1", "numpy>=1.26,<3"], check=True)
    child = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    raise SystemExit(subprocess.call([str(python), "-I", str(Path(__file__).resolve()), "--worker"], env=child))


if __name__ == "__main__":
    main()
