import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from hw4eval import *
import blockmodel
ext = pd.read_parquet(os.path.join(ROOT, "external.parquet"))
h, f, c, m = load()
TOT = pd.read_csv(os.path.join(ROOT, "..", "edgar_cache", "mgr", "_totals.csv"), dtype={"manager_id": str})


def mgr_measure(hv, scen, kind):
    s = SCEN[scen]
    t = TOT[(TOT.quarter_end == s["last_q"]) & (TOT.filing_date <= s["decision"])].set_index("manager_id").total_positions
    n197 = hv[hv.quarter_end == s["last_q"]].groupby("manager_id").stock_id.nunique().reindex(t.index).fillna(0)
    if kind == "share":
        return (t - n197 + 1) / (t + 1)
    return t - n197 + 1


def run(p, scens=("A", "B", "C")):
    def b(hv, fv, listed, cold, scen):
        mt = mgr_measure(hv, scen, p.get("out_kind", "share")) if p.get("w_out", 1.0) > 0 else None
        return blockmodel.build(hv, c, ext, m.manager_id.tolist(), listed, cold, p, fv=fv, mgr_totals=mt)
    return [evaluate(b, s, verbose=False) for s in scens]


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        r = run(json.loads(arg))
        avg = np.mean([x for rr in r for x in rr])
        avg = np.nanmean([x for rr in r for x in rr])
        print(f"{arg:60s} A: {r[0][0]:.3f} {r[0][1]:.3f} {r[0][2]:.3f} | B: {r[1][0]:.3f} {r[1][1]:.3f} {r[1][2]:.3f} | C: {r[2][0]:.3f} {r[2][1]:.3f} | avg {avg:.3f}", flush=True)
