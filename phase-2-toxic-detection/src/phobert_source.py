"""Resolve PhoBERT locally before requesting the official gated snapshot."""
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from requests.exceptions import RequestException, SSLError

HUB = "vinai/phobert-base"
LOCAL = Path(__file__).resolve().parents[1] / "pretrained" / "phobert-base"
FILES = ("config.json", "vocab.txt", "bpe.codes", "pytorch_model.bin")


def missing(folder):
    names = [name for name in FILES if not (folder / name).is_file()]
    if "pytorch_model.bin" in names and (folder / "model.safetensors").is_file():
        names.remove("pytorch_model.bin")
    return names


def manual():
    return (f"Open https://huggingface.co/{HUB}/tree/main in your browser, sign in "
            f"and accept the model terms. Save {', '.join(FILES)} directly in {LOCAL} "
            "and run train.py again.")


def source():
    if LOCAL.is_dir() and any(p.name != ".gitkeep" for p in LOCAL.iterdir()):
        absent = missing(LOCAL)
        if absent:
            raise SystemExit(f"Missing: {', '.join(absent)}. {manual()}")
        return str(LOCAL)

    try:
        cached = Path(snapshot_download(HUB, local_files_only=True))
    except LocalEntryNotFoundError:
        pass
    else:
        if not missing(cached):
            return str(cached)

    print(f"No complete local PhoBERT. Downloading {HUB} via HTTPS...", flush=True)
    try:
        folder = Path(snapshot_download(HUB, allow_patterns=list(FILES), max_workers=1))
    except SSLError:
        raise SystemExit("HTTPS certificate verification failed. " + manual()) from None
    except (RequestException, OSError) as exc:
        raise SystemExit(f"Cannot download PhoBERT ({type(exc).__name__}). {manual()}") from None
    absent = missing(folder)
    if absent:
        raise SystemExit(f"Incomplete snapshot: {', '.join(absent)}. {manual()}")
    return str(folder)
