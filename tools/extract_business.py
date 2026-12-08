"""Cut a business-overview passage (~900 words of prose) out of each saved filing text.

Anchor headings (Item 1 Business / Prospectus Summary / Overview / Our business ...) are tried in
document order; the first one followed by >= 400 words of prose wins (this skips the table of
contents). Boilerplate sentences about the prospectus are dropped.
"""
import os, re, sys
import pandas as pd

DOCS, OUT = sys.argv[1], sys.argv[2]
NWORDS = 900
ANCHORS = [re.compile(p, re.I) for p in (
    r"^\s*(item\s*1\.?\s*[-—–:]?\s*b\s?usines\s?s(\s*description)?|(item\s*4\.?\s*)?b\.\s*business overview)\s*\.?\s*$",
    r"^\s*(overview|business overview|our company|company overview|general)\s*\.?\s*$",
    r"^\s*(prospectus summary|summary)\s*\.?\s*$",
    r"^\s*(our business|business)\s*\.?\s*$")]
STOP = re.compile(r"^\s*(item\s*1a\.?.*|risk factors|summary risk factors|the offering|summary of risk factors|"
                  r"summary consolidated financial.*|summary historical.*)\s*$", re.I)
BOILER = re.compile(r"this summary|this prospectus|you should read|forward-looking|before investing|"
                    r"investment decision|unless the context|we use the terms|table of contents|underwriters|"
                    r"federal income tax|non-u\.s\. holders|"
                    r"incorporated by reference|annual report on form", re.I)


def is_prose(l):
    letters = [ch for ch in l if ch.isalpha()]
    return (len(l.split()) >= 12 and "." in l and letters
            and sum(ch.isupper() for ch in letters) / len(letters) < 0.2 and not BOILER.search(l))


def prose_after(lines, i):
    words = []
    for l in lines[i + 1:i + 400]:
        if STOP.match(l):
            break
        if is_prose(l):
            words += l.split()
        if len(words) >= NWORDS:
            break
    return words


rows = []
for f in sorted(os.listdir(DOCS)):
    if not f.endswith(".txt"):
        continue
    lines = [l.strip() for l in open(os.path.join(DOCS, f)).read().split("\n")]
    words = []
    for anchor in ANCHORS:
        for i, l in enumerate(lines):
            if anchor.match(l):
                w = prose_after(lines, i)
                if len(w) >= 400:
                    words = w
                    break
        if words:
            break
    if not words:  # fallback: longest prose run anywhere in the first third
        words = max((prose_after(lines, i) for i in range(0, len(lines) // 3, 50)), key=len)
    rows.append(dict(stock_id=f[:-4], business_text=" ".join(words[:NWORDS])))
df = pd.DataFrame(rows)
df.to_csv(OUT, index=False)
for r in df.itertuples():
    print(r.stock_id, len(r.business_text.split()), "|", r.business_text[:110])
