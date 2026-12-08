"""Download EDGAR submissions JSON (SIC code, filing index) for every company. Cache outside the repo."""
import json, os, sys, time, urllib.request
import pandas as pd
UA = "Lipi Singhal lipi.singhal@plaksha.edu.in"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = sys.argv[1]
c = pd.read_csv(os.path.join(ROOT, "data", "companies.csv"), dtype=str)
for cik in c.sec_cik:
    out = os.path.join(CACHE, f"{int(cik):010d}.json")
    if os.path.exists(out):
        continue
    req = urllib.request.Request(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json", headers={"User-Agent": UA})
    try:
        data = urllib.request.urlopen(req, timeout=30).read()
        open(out, "wb").write(data)
    except Exception as e:
        print("fail", cik, e)
    time.sleep(0.15)
print("done", len(os.listdir(CACHE)))
