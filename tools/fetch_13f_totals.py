"""For backtests only: each manager's whole-report position count and value per 2025 quarter,
read from the 13F-HR cover page (primary_doc.xml), with its filing date."""
import json, os, re, sys, time, urllib.request
import pandas as pd
UA = "Lipi Singhal lipi.singhal@plaksha.edu.in"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1]

def get(url):
    time.sleep(0.13)
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60).read()

m = pd.read_csv(os.path.join(ROOT, "data", "manager_info.csv"), dtype=str)
rows = []
for _, r in m.iterrows():
    p = os.path.join(OUT, f"{int(r.sec_cik):010d}.json")
    if not os.path.exists(p):
        open(p, "wb").write(get(f"https://data.sec.gov/submissions/CIK{int(r.sec_cik):010d}.json"))
    rec = pd.DataFrame(json.load(open(p))["filings"]["recent"])
    rec = rec[rec.form.isin(["13F-HR"]) & rec.reportDate.isin(["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"])]
    for _, f in rec.sort_values("filingDate").drop_duplicates("reportDate").iterrows():
        acc = f.accessionNumber.replace("-", "")
        x = os.path.join(OUT, f"{r.manager_id}_{f.reportDate}.xml")
        if not os.path.exists(x):
            try:
                open(x, "wb").write(get(f"https://www.sec.gov/Archives/edgar/data/{int(r.sec_cik)}/{acc}/primary_doc.xml"))
            except Exception as e:
                print("fail", r.manager_id, f.reportDate, e); continue
        s = open(x, errors="ignore").read()
        n = re.search(r"tableEntryTotal>\s*([\d,]+)", s); v = re.search(r"tableValueTotal>\s*([\d,]+)", s)
        rows.append(dict(manager_id=r.manager_id, quarter_end=f.reportDate, filing_date=f.filingDate,
                         total_positions=int(n.group(1).replace(",", "")) if n else None,
                         total_value=float(v.group(1).replace(",", "")) if v else None))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "_totals.csv"), index=False)
print(len(rows))
