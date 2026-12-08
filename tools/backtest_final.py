"""Run the exact make_vectors.build_vectors through the historical backtests A, B, C.
Needs the per-quarter 13F cover totals (tools/fetch_13f_totals.py) for the out-of-197 share."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from hw4eval import ROOT, SCEN, load, evaluate
import make_vectors as mv

TOT = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "..", "edgar_cache", "mgr", "_totals.csv"), dtype={"manager_id": str})
ext = pd.read_parquet(os.path.join(ROOT, "external.parquet"))
h, f, c, m = load()


def build(hv, fv, listed, cold, scen):
    s = SCEN[scen]
    t = TOT[(TOT.quarter_end == s["last_q"]) & (TOT.filing_date <= s["decision"])].set_index("manager_id").total_positions
    n197 = hv[hv.quarter_end == s["last_q"]].groupby("manager_id").stock_id.nunique().reindex(t.index).fillna(0)
    return mv.build_vectors(hv, fv, c, ext, m.manager_id.tolist(), listed, cold, (t - n197 + 1) / (t + 1))


for s in ["A", "B", "C"]:
    evaluate(build, s)
