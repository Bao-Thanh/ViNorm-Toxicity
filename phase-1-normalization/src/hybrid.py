"""E4: fixed phrase lexicon + context-gated slang. No fitted weights."""
import re
import unicodedata

# A phrase supplies evidence for accents. Never strip existing accents in output.
PHRASES = """
nhìn như|trông như|giống như|hình như|y như|như vậy|như thế|như nào
nhìn thấy|nhìn vào|nhìn lại|nhìn đẹp|nhìn rất|nhìn chán|nhìn cái|nhìn mặt
nghe như|nói như|làm như|ăn như|viết như|chơi như|tệ như|xấu như|ngu như
nhu cầu|nhu yếu phẩm|nhu mì|như ý|như nhau|cũng như|nếu như|như mình
không thích|không có|không biết|không hiểu|không đúng|không phải|không được
rất tốt|rất đẹp|rất tệ|quá tệ|quá đẹp|ngon quá|ngu quá|xấu quá|thật sự
sản phẩm|chất lượng|dịch vụ|tư vấn|nhiệt tình|giao hàng|thái độ|nhân viên
bình luận|nói chuyện|im đi|đồ ngu|đẹp trai|dễ thương|mọi người|cảm ơn
""".strip().replace("\n", "|")
SLANG = {"ko": "không", "khum": "không", "k0": "không", "hok": "không",
         "đc": "được", "mik": "mình", "mn": "mọi người", "kbh": "không bao giờ"}
COMPARISONS = set("nhìn trông nghe nói làm ăn viết chơi tệ xấu ngu".split())
TOKEN = re.compile(r"(?:https?://|www\.)\S+|\S+@\S+|[@#]\w+|\w+|[^\s]", re.I)


def bare(word):
    return "".join(c for c in unicodedata.normalize("NFD", word.replace("đ", "d"))
                   if not unicodedata.combining(c))


INDEX = {}
for phrase in PHRASES.split("|"):
    parts = phrase.split()
    INDEX.setdefault(bare(parts[0]), []).append(parts)


def normalize(text):
    text = unicodedata.normalize("NFC", text)
    tokens = list(TOKEN.finditer(text))
    original = [m.group() for m in tokens]
    words = [s.lower() for s in original]
    result = words.copy()
    for i, token in enumerate(words):
        if token in SLANG and original[i].islower():
            result[i] = SLANG[token]
        elif re.fullmatch("nguu{2,}", token):
            result[i] = "ngu"

    # Resolve overlaps only when all matching phrases agree on this token.
    votes = [set() for _ in words]
    for i, token in enumerate(result):
        for phrase in INDEX.get(bare(token), ()):
            end = i + len(phrase)
            if end > len(tokens) or "\n" in text[tokens[i].start():tokens[end-1].end()]:
                continue
            if all(src in (dst, bare(dst)) for src, dst in zip(result[i:end], phrase)):
                for j, dst in enumerate(phrase, i):
                    votes[j].add(dst)
    for i, options in enumerate(votes):
        if len(options) == 1:
            result[i] = next(iter(options))

    # Avoid expanding isolated CC, mail headers and units of volume.
    for i in range(2, len(tokens)):
        if (original[i] == "cc" and result[i-1] == "như" and result[i-2] in COMPARISONS
                and "\n" not in text[tokens[i-2].start():tokens[i].end()]
                and (i+1 == len(words) or words[i+1] in {".", "!", "?", ",", "…", "vậy", "thế"})):
            result[i] = "con cặc"

    chunks, last = [], 0
    for m, src, dst in zip(tokens, original, result):
        if src.lower() == dst:
            continue
        if src.isupper():
            dst = dst.upper()
        elif src[0].isupper():
            dst = dst.capitalize()
        chunks.extend((text[last:m.start()], dst))
        last = m.end()
    return "".join(chunks) + text[last:]
