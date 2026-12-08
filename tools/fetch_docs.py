"""Pick one dated SEC document per company and save its plain text (cache outside the repo).

Rules (all documents published before the relevant cutoff):
- IPO companies (2025H2 and 2026): the latest S-1/F-1 (or amendment) with a substantial
  primary document filed strictly BEFORE the listing date (pre-IPO prospectus).
- Established companies: the latest annual report (10-K / 20-F / 40-F) filed on or before
  2025-06-30, so the same text is valid for the 2025 backtests and the final tables.
"""
import json, os, re, sys, time, html, urllib.request
import pandas as pd

UA = "Lipi Singhal lipi.singhal@plaksha.edu.in"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUB, OUT = sys.argv[1], sys.argv[2]
EST_CUTOFF = "2025-06-30"


def get(url):
    time.sleep(0.15)
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "identity"})
    return urllib.request.urlopen(req, timeout=60).read()


def filings(cik):
    d = json.load(open(os.path.join(SUB, f"{int(cik):010d}.json")))
    frames = [pd.DataFrame(d["filings"]["recent"])]
    for f in d["filings"].get("files", []):
        cache = os.path.join(SUB, f["name"])
        if not os.path.exists(cache):
            open(cache, "wb").write(get("https://data.sec.gov/submissions/" + f["name"]))
        frames.append(pd.DataFrame(json.load(open(cache))))
    return pd.concat(frames, ignore_index=True)


def to_text(raw):
    s = raw.decode("utf-8", errors="ignore")
    s = re.sub(r"(?is)<(script|style|ix:header)[^>]*>.*?</\1>", " ", s)
    s = re.sub(r"(?i)<br\s*/?>|</(p|div|tr|li|h\d|table)>", "\n", s)
    s = re.sub(r"(?s)<[^>]+>", " ", s)
    s = html.unescape(s).replace("\xa0", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n", s)
    return s


c = pd.read_csv(os.path.join(ROOT, "data", "companies.csv"), dtype=str)
meta = []
for _, r in c.iterrows():
    out = os.path.join(OUT, f"{r.stock_id}.txt")
    f = filings(r.sec_cik)
    if r.status == "established":
        cand = f[f.form.isin(["10-K", "20-F", "40-F"]) & (f.filingDate <= EST_CUTOFF)]
    else:
        cand = f[f.form.isin(["S-1", "S-1/A", "F-1", "F-1/A"]) & (f.filingDate < r.listing_date)]
        cand = cand[cand["size"].astype(int) > 300_000] if (cand["size"].astype(int) > 300_000).any() else cand
    cand = cand.sort_values("filingDate", ascending=False)
    if cand.empty:
        print("NO DOC", r.stock_id, r.ticker)
        continue
    # walk back through candidates until the primary document is a full prospectus/report
    for _, row in cand.head(8).iterrows():
        acc = row.accessionNumber.replace("-", "")
        url = f"https://www.sec.gov/Archives/edgar/data/{int(r.sec_cik)}/{acc}/{row.primaryDocument}"
        if os.path.exists(out) and os.path.getsize(out) > 150_000:
            break
        try:
            text = to_text(get(url))
        except Exception as e:
            print("fail", r.stock_id, url, e)
            continue
        if len(text) > 150_000 or not os.path.exists(out) or len(text) > os.path.getsize(out):
            open(out, "w").write(text)
        if len(text) > 150_000:
            break
    meta.append(dict(stock_id=r.stock_id, form=row.form, filing_date=row.filingDate, url=url))
    print(r.stock_id, r.ticker, row.form, row.filingDate, os.path.getsize(out) if os.path.exists(out) else -1, flush=True)
pd.DataFrame(meta).to_csv(os.path.join(OUT, "_sources.csv"), index=False)
