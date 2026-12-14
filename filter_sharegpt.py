"""Split ShareGPT into per-language files, for a non-English workload.

The draft model is weaker outside English, so non-English conversations should
have lower acceptance. This picks conversations whose first user message is
mostly in one script and writes them in the same ShareGPT format, so
`vllm bench serve --dataset-name sharegpt --dataset-path <file>` reads them as is.

Usage (login node, no GPU needed):
    python ~/specctl/filter_sharegpt.py
Writes $RCAC_SCRATCH/data/sharegpt_<lang>.json and prints how many each has.
"""
import json, os, re

DATA = os.path.join(os.environ.get("RCAC_SCRATCH", "."), "data")
SRC = os.path.join(DATA, "ShareGPT_V3_unfiltered_cleaned_split.json")
SCRIPTS = {
    "zh": re.compile(r"[一-鿿]"),                 # Chinese characters
    "ja": re.compile(r"[぀-ヿ]"),                 # Japanese kana
    "ko": re.compile(r"[가-힯]"),                 # Korean Hangul
    "ru": re.compile(r"[Ѐ-ӿ]"),                 # Cyrillic
}
MIN_SHARE = 0.3        # at least this share of letters in the script

def first_turns(conv):
    turns = conv.get("conversations", [])
    if len(turns) < 2 or turns[0].get("from") != "human" or turns[1].get("from") != "gpt":
        return None
    return turns[0]["value"], turns[1]["value"]

def lang_of(text, min_letters=20):
    letters = [c for c in text if c.isalpha()]
    if len(letters) < min_letters:
        return None
    for lang, pat in SCRIPTS.items():
        if len(pat.findall(text)) / len(letters) >= MIN_SHARE:
            # kana also contains kanji; Chinese text has no kana
            if lang == "zh" and SCRIPTS["ja"].search(text):
                continue
            return lang
    return None

data = json.load(open(SRC))
out = {k: [] for k in SCRIPTS}
for conv in data:
    t = first_turns(conv)
    if not t:
        continue
    lang = lang_of(t[0])
    if lang and lang_of(t[1], min_letters=5) == lang:   # reply in the same language
        out[lang].append(conv)

for lang, convs in out.items():
    path = os.path.join(DATA, f"sharegpt_{lang}.json")
    json.dump(convs, open(path, "w"), ensure_ascii=False)
    print(f"{lang}: {len(convs):6d} conversations -> {path}")
