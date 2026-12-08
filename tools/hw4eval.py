"""Historical backtests that mirror the three HW4 tests, with strict information cutoffs.

Scenario  decision date  training holdings          cold listings (Tests 1-2)          Test 3 target
A         2025-11-17     quarters <= 2025-09-30     2025H2 IPOs listed after 30 Sep     new holdings at 2025-12-31
B         2025-08-15     quarters <= 2025-06-30     2025H2 IPOs listed Jul-Sep          new holdings at 2025-12-31 (2 quarters ahead)
"""
import itertools
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load():
    d = os.path.join(ROOT, "data")
    h = pd.read_csv(os.path.join(d, "holdings.csv"), dtype={"manager_id": str, "stock_id": str})
    f = pd.read_csv(os.path.join(d, "filings.csv"), dtype=str)
    c = pd.read_csv(os.path.join(d, "companies.csv"), dtype=str)
    m = pd.read_csv(os.path.join(d, "manager_info.csv"), dtype={"manager_id": str})
    return h, f, c, m


SCEN = {
    "A": dict(decision="2025-11-17", last_q="2025-09-30", cold_from="2025-10-01", cold_to="2025-12-31",
              t3_base_q="2025-09-30", t3_target_q="2025-12-31"),
    "B": dict(decision="2025-08-15", last_q="2025-06-30", cold_from="2025-07-01", cold_to="2025-09-30",
              t3_base_q="2025-06-30", t3_target_q="2025-12-31"),
    # like B, but every 2025H2 listing is cold and judged at 2025-12-31 (more listings, more power)
    "C": dict(decision="2025-08-15", last_q="2025-06-30", cold_from="2025-07-01", cold_to="2025-12-31",
              t3_base_q="2025-06-30", t3_target_q="2025-12-31", outcome_q="2025-12-31", skip_t3=True),
    # the real submission: everything public by 2026-03-02
    "FINAL": dict(decision="2026-03-02", last_q="2025-12-31", cold_from="2026-03-02", cold_to="2026-06-30",
                  t3_base_q=None, t3_target_q=None),
}


def visible(h, f, c, scen):
    """Holdings/filings an analyst could see at the decision date; stocks listed by then."""
    s = SCEN[scen]
    hv = h[(h.filing_date <= s["decision"]) & (h.quarter_end <= s["last_q"])].copy()
    fv = f[(f.filing_date <= s["decision"]) & (f.quarter_end <= s["last_q"])].copy()
    listed = c[(c.status == "established") | (c.listing_date <= s["last_q"])].stock_id.tolist()
    cold = c[(c.status != "established") & (c.listing_date >= s["cold_from"]) & (c.listing_date <= s["cold_to"])].stock_id.tolist()
    return hv, fv, listed, cold


def auc(scores, y):
    scores, y = np.asarray(scores, float), np.asarray(y, bool)
    pos, neg = scores[y], scores[~y]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    allv = np.concatenate([pos, neg])
    ranks = pd.Series(allv).rank(method="average").to_numpy()
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def cos_matrix(U, V):
    Un = U / np.linalg.norm(U, axis=1, keepdims=True)
    Vn = V / np.linalg.norm(V, axis=1, keepdims=True)
    return Un @ Vn.T


def first_qe(date):
    for q in ["2025-09-30", "2025-12-31", "2026-03-31", "2026-06-30"]:
        if date <= q:
            return q


def tests_12(U, V, mids, sids, h, f, c, cold, outcome_q=None):
    """Test 1 (mean AUC over cold listings) and Test 2 (pairwise matching)."""
    C = pd.DataFrame(cos_matrix(U, V), index=mids, columns=sids)
    lst = c.set_index("stock_id").listing_date
    per, holders, filers = {}, {}, {}
    for s in cold:
        q = outcome_q or first_qe(lst[s])
        fil = sorted(set(f[f.quarter_end == q].manager_id) & set(mids))
        held = set(h[(h.quarter_end == q) & (h.stock_id == s)].manager_id) & set(fil)
        if len(held) < 3:
            continue
        y = np.array([m in held for m in fil])
        per[s] = auc(C.loc[fil, s].to_numpy(), y)
        holders[s], filers[s] = held, set(fil)
    t1 = float(np.mean(list(per.values()))) if per else np.nan
    pair_scores = []
    for a, b in itertools.combinations(per.keys(), 2):
        common = filers[a] & filers[b]
        I = [i for i in holders[a] - holders[b] if i in common]
        J = [j for j in holders[b] - holders[a] if j in common]
        if not I or not J:
            continue
        ca, cb = C.loc[I, a].to_numpy(), C.loc[I, b].to_numpy()
        da, db = C.loc[J, a].to_numpy(), C.loc[J, b].to_numpy()
        diff = (ca[:, None] + db[None, :]) - (cb[:, None] + da[None, :])
        pair_scores.append(np.mean((diff > 0) + 0.5 * (diff == 0)))
    t2 = float(np.mean(pair_scores)) if pair_scores else np.nan
    return t1, t2, len(per)


def test_3(U, V, mids, sids, h, f, base_q, target_q, candidates):
    """Per investor: rank candidate stocks it did not hold at base_q; outcome = held at target_q.
    AUC within 4 popularity groups (by number of holders at base_q), averaged."""
    C = pd.DataFrame(cos_matrix(U, V), index=mids, columns=sids)
    hb = h[h.quarter_end == base_q]
    ht = h[h.quarter_end == target_q]
    pop = hb.groupby("stock_id").manager_id.nunique().reindex(candidates).fillna(0)
    held_b = hb.groupby("manager_id").stock_id.apply(set).to_dict()
    held_t = ht.groupby("manager_id").stock_id.apply(set).to_dict()
    filers_t = set(f[f.quarter_end == target_q].manager_id) & set(mids)
    # new holders per stock
    newh = {s: 0 for s in candidates}
    for m in filers_t:
        for s in held_t.get(m, set()) - held_b.get(m, set()):
            if s in newh:
                newh[s] += 1
    cands = [s for s in candidates if newh[s] >= 3]
    groups = pd.qcut(pop[cands].rank(method="first"), 4, labels=False)
    res = []
    for m in filers_t:
        hbm, htm = held_b.get(m, set()), held_t.get(m, set())
        aucs = []
        for g in range(4):
            ss = [s for s in cands if groups[s] == g and s not in hbm]
            if len(ss) < 3:
                continue
            y = np.array([s in htm for s in ss])
            if y.all() or (~y).all():
                continue
            aucs.append(auc(C.loc[m, ss].to_numpy(), y))
        if aucs:
            res.append(np.mean(aucs))
    return float(np.mean(res)), len(res)


def evaluate(build, scen, verbose=True):
    """build(hv, fv, listed, cold, scen) -> (U df indexed by manager_id, V df indexed by stock_id)."""
    h, f, c, m = load()
    hv, fv, listed, cold = visible(h, f, c, scen)
    U, V = build(hv, fv, listed, cold, scen)
    mids, sids = list(U.index), list(V.index)
    s = SCEN[scen]
    t1, t2, n = tests_12(U.to_numpy(), V.to_numpy(), mids, sids, h, f, c, cold, s.get("outcome_q"))
    if s.get("skip_t3"):
        if verbose:
            print(f"[{scen}] T1={t1:.4f} (n={n})  T2={t2:.4f}  (Test 3 not run)")
        return t1, t2, np.nan
    t3, n3 = test_3(U.to_numpy(), V.to_numpy(), mids, sids, h, f, s["t3_base_q"], s["t3_target_q"], listed)
    if verbose:
        print(f"[{scen}] T1={t1:.4f} (n={n})  T2={t2:.4f}  T3={t3:.4f} (inv={n3})")
    return t1, t2, t3
