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


def encoder_shapes(config):
    """Required parameters of a RoBERTa encoder, without the task-specific head."""
    h, inner = config["hidden_size"], config["intermediate_size"]
    shapes = {
        "embeddings.word_embeddings.weight": (config["vocab_size"], h),
        "embeddings.position_embeddings.weight": (config["max_position_embeddings"], h),
        "embeddings.token_type_embeddings.weight": (config.get("type_vocab_size", 2), h),
        "embeddings.LayerNorm.weight": (h,),
        "embeddings.LayerNorm.bias": (h,),
    }
    for i in range(config["num_hidden_layers"]):
        blocks = {
            "attention.self.query": (h, h),
            "attention.self.key": (h, h),
            "attention.self.value": (h, h),
            "attention.output.dense": (h, h),
            "attention.output.LayerNorm": (h,),
            "intermediate.dense": (inner, h),
            "output.dense": (h, inner),
            "output.LayerNorm": (h,),
        }
        for block, shape in blocks.items():
            prefix = f"encoder.layer.{i}.{block}"
            shapes[prefix + ".weight"] = shape
            shapes[prefix + ".bias"] = shape[:1]
    return shapes


def encoder_weights(checkpoint, config):
    """Find a single consistent encoder namespace in a flat or wrapped state dict."""
    import torch

    anchor = "embeddings.word_embeddings.weight"
    candidates = []
    details = []

    def inspect(obj, path, depth):
        if not isinstance(obj, dict):
            return
        names = [k for k in obj if isinstance(k, str)]
        details.append(f"{path}: {len(obj)} entries, first keys {ascii(names[:5])[:350]}")
        for key in names:
            if key == anchor or key.endswith("." + anchor):
                candidates.append((path, obj, key[:-len(anchor)]))
        if depth < 3:
            for name in ("state_dict", "model_state_dict", "model", "module", "roberta", "network"):
                if name in obj:
                    inspect(obj[name], path + "." + name, depth + 1)

    inspect(checkpoint, "root", 0)
    if len(candidates) != 1:
        raise ValueError(f"Found {len(candidates)} encoder prefixes, expected one. "
                         + " | ".join(details[:6] or [type(checkpoint).__name__]))
    path, state, prefix = candidates[0]
    print(f"Detected encoder: {path}, prefix={ascii(prefix)}", flush=True)
    normalized = {}
    for name, shape in encoder_shapes(config).items():
        key = prefix + name
        value = state.get(key)
        if not isinstance(value, torch.Tensor) or not value.is_floating_point():
            raise ValueError(f"Missing or invalid encoder tensor: {key}")
        if tuple(value.shape) != shape:
            raise ValueError(f"{key}: expected {shape} from config.json, got {tuple(value.shape)}")
        normalized["roberta." + name] = value
    print(f"Verified {len(normalized)} encoder tensors.", flush=True)
    return normalized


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
    weights = encoder_weights(weights, config)
    # Safetensors requires separate storage for aliased tensors.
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
        try:
            convert(LOCAL)
        except ValueError as exc:
            raise SystemExit(f"PhoBERT conversion stopped: {exc}") from None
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
