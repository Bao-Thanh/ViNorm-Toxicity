"""Fine-tune one binary PhoBERT classifier using original train and dev only."""

if __name__ == "__main__":
    from normalize import use_project_python
    use_project_python()
    import sys
    if sys.platform == "win32":
        try:
            import truststore
        except ImportError:
            print("For Windows certificate support, install Phase 2 requirements.txt")
        else:
            truststore.inject_into_ssl()
    print("ViNorm: OpenBLAS threads=1 | loading PyTorch...", flush=True)

import random
from pathlib import Path
import torch

if __name__ == "__main__":
    print("ViNorm: loading Transformers and preprocessing libraries...", flush=True)
from transformers import AutoModelForSequenceClassification, PhobertTokenizer, set_seed

from phobert_source import source
from detector import (MODEL, MARKER, encode, keys, metrics, parser, positive,
                      probabilities, read_rows, write_json)

EPOCHS = 3


def select(labels, scores):
    trials = []
    for i in range(5, 100, 5):
        threshold = i/100
        result = metrics(labels, [int(p >= threshold) for p in scores])
        trials.append(dict(threshold=threshold, **result))
    return max(trials, key=lambda r: (r["macro_f1"], -abs(r["threshold"]-.5)))


def main():
    cli = parser(__doc__)
    cli.add_argument("--epochs", type=positive, default=EPOCHS)
    cli.add_argument("--max-length", type=positive, default=128)
    cli.add_argument("--lr", type=float, default=2e-5)
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    if not 4 <= args.max_length <= 256 or not 0 < args.lr < 1:
        cli.error("Use max-length 4..256 and 0 < lr < 1")
    set_seed(args.seed)
    train, dev = read_rows("train"), read_rows("dev")
    overlap = len(keys(train) & keys(dev))
    print(f"Train {len(train)} | dev {len(dev)} | shared texts {overlap} | {args.device}")
    if overlap:
        print("WARNING: check overlapping texts before reporting results.")
    if any({r["label"] for r in rows} != {0, 1} for rows in (train, dev)):
        raise ValueError("Both classes are required in train and dev")
    path = source()
    print("PhoBERT:", path, flush=True)
    tokenizer = PhobertTokenizer.from_pretrained(path, local_files_only=True)
    safe = (Path(path) / "model.safetensors").is_file()
    print("Weights:", "model.safetensors" if safe else "pytorch_model.bin", flush=True)
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=safe, weights_only=True,
            num_labels=2, id2label={0: "clean", 1: "toxic"},
            label2id={"clean": 0, "toxic": 1}).to(args.device)
    except OSError:
        if safe:
            raise
        with (Path(path) / "pytorch_model.bin").open("rb") as stream:
            header = stream.read(4)
        if header.startswith(bytes([0x80, 0x02])):
            raise SystemExit(f"Legacy checkpoint could not be read by torch {torch.__version__}. "
                             "Run Phase 2 src/convert_phobert.py once, then retry train.py.") from None
        raise
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print("Segmenting train and dev...", flush=True)
    x, dx = [encode(tokenizer, [r["content"] for r in rows], args.max_length)
             for rows in (train, dev)]
    dy = [r["label"] for r in dev]
    MODEL.mkdir(parents=True, exist_ok=True)
    MARKER.touch()
    best, history = None, []
    order = list(range(len(x)))
    for epoch in range(1, args.epochs+1):
        model.train()
        random.shuffle(order)
        total = 0
        for start in range(0, len(order), args.batch_size):
            ids = order[start:start+args.batch_size]
            batch = tokenizer.pad([x[i] for i in ids], return_tensors="pt").to(args.device)
            labels = torch.tensor([train[i]["label"] for i in ids], device=args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(ids)
            if start % (100*args.batch_size) == 0:
                print(f"Epoch {epoch}/{args.epochs} | {start+len(ids)}/{len(x)} | loss {loss.item():.4f}", flush=True)
        trial = select(dy, probabilities(model, tokenizer, dx, args.batch_size))
        trial.update(epoch=epoch, train_loss=total/len(x))
        history.append(trial)
        print(f"Dev Macro-F1 {trial['macro_f1']:.4f} | threshold {trial['threshold']}", flush=True)
        if best is None or trial["macro_f1"] > best["macro_f1"]:
            best = trial
            model.save_pretrained(MODEL, safe_serialization=True)
            tokenizer.save_pretrained(str(MODEL))
    write_json(MODEL / "selection.json", dict(**vars(args), source=path, best=best,
               threshold=best["threshold"], history=history, train_dev_overlap=overlap))
    MARKER.unlink()
    print(f"Best epoch {best['epoch']} | saved {MODEL}")


if __name__ == "__main__":
    main()
