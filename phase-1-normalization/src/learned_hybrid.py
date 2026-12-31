"""E5: train-only edit dictionary and accent recovery with bidirectional bigrams."""
from collections import Counter, defaultdict
from functools import lru_cache
from math import sqrt
import json
import re
import unicodedata

from vinorm import TOKEN, align, distance, restore, save_json, words

FILES = ("dictionary.json", "language_model.json", "config.json")
PROTECTED = re.compile(r"(?:https?://|www\.)\S+|\S+@\S+|[@#]\w+", re.I)
NEGATIONS = {"không", "chưa", "chẳng", "chả", "đừng", "chớ", "đâu", "khỏi"}
THRESHOLDS = (.45, .55, .65, .75, .85, .95)


@lru_cache(maxsize=50000)
def fold(token):
    return "".join(c for c in unicodedata.normalize("NFD", token.replace("đ", "d"))
                   if not unicodedata.combining(c))


def features(sentence, i):
    if i and sentence[i-1].isalpha():
        yield "L:" + fold(sentence[i-1])
    if i+1 < len(sentence) and sentence[i+1].isalpha():
        yield "R:" + fold(sentence[i+1])


def nfc(text):
    return unicodedata.normalize("NFC", text)


def learn(rows):
    edits, accents = defaultdict(Counter), defaultdict(Counter)
    observed = Counter()
    contexts = defaultdict(Counter)
    for row in rows:
        row = {k:nfc(row[k]) for k in ("original", "normalized")}
        source, targets = align(row)
        observed.update(source)
        for src, dst in zip(source, targets):
            if not src.isalpha() or not dst or not all(w.isalpha() for w in dst.split()):
                continue
            edits[src][dst] += 1
        # Synthetic unaccented inputs are counted separately from genuine user edits.
        gold = words(row["normalized"])
        for i, word in enumerate(gold):
            if word.isalpha():
                accents[fold(word)][word] += 1
                contexts[word].update(features(gold, i))

    rules = {}
    for src, counts in edits.items():
        # Unaligned examples provide no evidence to replace the source.
        counts[src] += observed[src] - sum(counts.values())
        kept = {t:n for t,n in counts.items() if n >= 2 or t == src}
        if any(t != src for t in kept):
            rules[src] = kept
    variants = {}
    for src, counts in accents.items():
        if len(src) < 2:
            continue
        options = {t:n for t,n in counts.items() if n >= 2 or t == src}
        if any(t != src for t in options):
            variants[src] = options
    lm = {word:{k:n for k,n in counts.items() if n >= 2}
          for word, counts in contexts.items()}
    return {"rules":rules, "accents":variants}, lm


def choice_v1(token, neighbors, lex, lm):
    # Prefer real spelling edits. Require a seen neighbor for synthetic restorations.
    real = lex["rules"].get(token)
    counts = real or lex["accents"].get(token)
    if not counts:
        return None, 0
    weights = {}
    for candidate, count in counts.items():
        parts = candidate.split()
        support = sum(lm.get(parts[0] if key.startswith("L:") else parts[-1], {}).get(key, 0)
                      for key in neighbors)
        if candidate != token and not support and (not real or token == "cc"):
            continue
        weights[candidate] = count * (1 + min(10, support))
    if not weights:
        return None, 0
    # Retain some evidence for keeping an unseen spelling as-is.
    weights[token] = max(1, weights.get(token, 0))
    ranked = sorted(weights, key=weights.get, reverse=True)
    best = ranked[0]
    if best == token or weights[best] == weights[ranked[1]]:
        return None, 0
    return best, weights[best] / sum(weights.values())


# Protect tokens before considering even a high-scoring dictionary entry.
SPECIAL = re.compile(
    r"(?<!\w)(?:[:;=8][\-^']?[vVpPdDoOxX]+|[xX][dD]+)(?!\w)"
    r"|(?<!\w)(?:\w\.)+\w(?!\w)|\b\d+(?:[.,]\d+)?\s*cc\b", re.I)
KEEP = NEGATIONS | {"ngu", "dốt", "đần", "khùng", "điên", "cút", "chết"}


def choice(token, neighbors, lex, lm):
    direct = lex["rules"].get(token, {})
    accents = lex["accents"].get(token, {})
    if not (direct or accents):
        return None, 0

    # The two evidence sources have different sizes. Compare relative support
    # within each source instead of letting common clean words swamp edits.
    total = sum(direct.values()) or 1
    accent_total = sum(accents.values()) or 1
    ambiguous = sum(t != token for t in direct) > 1
    weights = {}
    for dst in sorted(direct.keys() | accents.keys()):
        parts = dst.split()
        counts = [lm.get(parts[0] if key.startswith("L:") else parts[-1], {}).get(key, 0)
                  for key in neighbors]
        evidence = sum(counts)
        if dst != token:
            if not evidence and (dst not in direct or ambiguous or token == "cc"):
                continue
            # A known unchanged word needs both neighbors to justify adding
            # accents from synthetic examples alone.
            if dst not in direct and accents.get(token, 0) >= 2 and sum(bool(c) for c in counts) < 2:
                continue
        prior = max(direct.get(dst, 0) / total, accents.get(dst, 0) / accent_total)
        weights[dst] = prior * (1 + min(12, sqrt(evidence) * 2))
    weights[token] = max(weights.get(token, 0), 1 / max(2, total, accent_total))
    best = max(weights, key=weights.get)
    if best == token:
        return None, 0
    # Abstain on close alternatives, independently of the tuned threshold.
    runner_up = max(v for k,v in weights.items() if k != best)
    if weights[best] < 1.25 * runner_up:
        return None, 0
    return best, weights[best] / sum(weights.values())


def propose(text, lex, lm, version=2):
    matches = list(TOKEN.finditer(text))
    tokens = [m.group().lower() for m in matches]
    protected = {i for m in PROTECTED.finditer(text) for i in range(m.start(), m.end())}
    if version == 2:
        protected.update(i for m in SPECIAL.finditer(text) for i in range(m.start(), m.end()))
        # Residual combining marks (including malformed doubled accents) must
        # never leave adjacent fragments eligible for abbreviation expansion.
        for idx, ch in enumerate(text):
            if unicodedata.category(ch).startswith("M"):
                protected.update((idx-1, idx+1))
    options = []
    for i, (m, token) in enumerate(zip(matches, tokens)):
        if version == 2 and (token in KEEP or (len(token)>1 and not m.group().islower())
                             or m.end()-1 in protected):
            options.append((None, 0))
            continue
        if (not token.isalpha() or token in NEGATIONS or m.start() in protected
                or (len(token)>1 and m.group().isupper())):
            options.append((None, 0))
            continue
        choose = choice_v1 if version == 1 else choice
        options.append(choose(token, tuple(features(tokens, i)), lex, lm))
    return options


def apply(text, options, threshold):
    return restore(text, [dst if weight >= threshold else None for dst, weight in options])


def fit(train, dev, out):
    if not train or not dev:
        raise ValueError("E5 cần dữ liệu train và dev.")
    lex, lm = learn(train)
    losses = dict.fromkeys(THRESHOLDS, 0)
    for row in dev:
        text = nfc(row["original"])
        options = propose(text, lex, lm)
        gold = nfc(row["normalized"]).split()
        cache = {}
        for t in losses:
            output = apply(text, options, t)
            if output not in cache:
                cache[output] = distance(output.split(), gold)
            losses[t] += cache[output]
    threshold = min(losses, key=lambda t:(losses[t], -t))
    save_json(out / FILES[0], lex)
    save_json(out / FILES[1], lm)
    save_json(out / FILES[2], dict(version=2, threshold=threshold, dev_edits=losses))
    print(f"E5: {len(lex['rules'])} mappings, {len(lex['accents'])} accent keys, threshold={threshold}")


def checkpoint_version(folder):
    try:
        return json.loads((folder / "config.json").read_text(encoding="utf8"))["version"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def load(folder):
    lex, lm, config = [json.loads((folder / name).read_text(encoding="utf8")) for name in FILES]
    version = config["version"]
    if version not in (1, 2):
        raise ValueError("Unsupported E5 checkpoint")
    def predict(texts):
        if version == 2:
            texts = map(nfc, texts)
        return [apply(t, propose(t, lex, lm, version), config["threshold"]) for t in texts]
    return predict
