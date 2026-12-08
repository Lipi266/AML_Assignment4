"""make_vectors.py: rebuild stocks.csv and managers.csv offline from data/ and external.parquet.

Usage:  python make_vectors.py            (writes stocks.csv and managers.csv next to this file)

Every stock and investor gets 16 numbers in three blocks; the bank scores a pair by cosine.
  d1-d9    content block. Stocks: the company's own pre-cutoff SEC text (business section of its
           pre-IPO S-1/F-1, or of an annual report filed by 30 Jun 2025), embedded locally with three
           approved models and projected on 9 principal axes fitted on stocks already trading.
           Investors: the centroid of the stocks they hold (recent quarters count more).
  d10-d15  collaborative block. A rank-6 SVD of the investor x stock holdings matrix (plus recent
           additions). New listings, which have no holdings, get a ridge prediction from d1-d9.
  d16      appetite for new listings. Stocks: 1 for any company listed in 2025-26, 0 otherwise.
           Investors: a standardised mix of how often they took up 2025 listings and how much of
           their whole 13F book lies outside the 197 widely held stocks.
Nothing here is random; numpy SVD and solve are deterministic.
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
K = 16
PARAMS = dict(
    emb=["bge", "e5", "mpnet"],  # embedding columns of external.parquet, concatenated
    kc=9,                        # content dims
    kf=6,                        # collaborative dims
    decay=0.5,                   # weight of a quarter = decay ** (quarters before the latest)
    adds_w=1.0,                  # extra weight on positions newly opened in a quarter
    ridge=10.0,                  # ridge penalty, content -> collaborative coordinates
    kappa=0.6,                   # scale of the investor's new-listing appetite (d16)
    eta=1.0,                     # stocks' d16 value for a 2025-26 listing
    prior=2.0,                   # pseudo-chances when smoothing an investor's take-up rate
)
CUTOFF = "2026-03-02"  # holdings must have been public by this date


def unit(A):
    return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)


def holdings_matrix(hv, managers, stocks, decay):
    """Investor x stock, entry = weight of the most recent quarter the position was reported."""
    qs = sorted(hv.quarter_end.unique())
    mi = {x: i for i, x in enumerate(managers)}
    si = {x: i for i, x in enumerate(stocks)}
    M = np.zeros((len(managers), len(stocks)))
    for k, q in enumerate(qs):
        hq = hv[(hv.quarter_end == q) & hv.stock_id.isin(si)]
        A = np.zeros_like(M)
        A[hq.manager_id.map(mi).to_numpy(), hq.stock_id.map(si).to_numpy()] = 1
        M = np.maximum(M, decay ** (len(qs) - 1 - k) * A)
    return M


def adds_matrix(hv, managers, stocks, decay):
    """1 (decayed) where a position appears in a quarter after being absent the quarter before."""
    qs = sorted(hv.quarter_end.unique())
    mi = {x: i for i, x in enumerate(managers)}
    si = {x: i for i, x in enumerate(stocks)}
    A = np.zeros((len(managers), len(stocks)))
    prev = None
    for k, q in enumerate(qs):
        hq = hv[(hv.quarter_end == q) & hv.stock_id.isin(si)]
        cur = set(zip(hq.manager_id, hq.stock_id))
        if prev is not None:
            w = decay ** (len(qs) - 1 - k)
            for mg, st in sorted(cur - prev):
                A[mi[mg], si[st]] = max(A[mi[mg], si[st]], w)
        prev = cur
    return A


def appetite(hv, fv, c, managers, warm, out_share, prior):
    """Standardised appetite for new listings (higher = more likely to own a fresh IPO)."""
    lst = c.set_index("stock_id").listing_date
    new = [s for s in warm if isinstance(lst.get(s), str)]
    parts = []
    if new:
        took = hv[hv.stock_id.isin(new)].groupby("manager_id").size().reindex(managers).fillna(0)
        chances = pd.Series(0.0, index=managers)
        for q in sorted(fv.quarter_end.unique()):
            n_av = sum(lst[s] <= q for s in new)
            filed = fv[fv.quarter_end == q].manager_id.unique()
            chances[chances.index.isin(filed)] += n_av
        base = took.sum() / max(chances.sum(), 1)
        rate = np.log((took + prior * base) / (chances + prior))
        parts.append((rate - rate.mean()) / rate.std())
    if out_share is not None:
        z = np.log(out_share.reindex(managers).fillna(out_share.median()))
        parts.append((z - z.mean()) / z.std())
    if not parts:
        return np.zeros(len(managers))
    z = sum(parts)
    return ((z - z.mean()) / z.std()).to_numpy()


def build_vectors(hv, fv, c, ext, managers, warm, cold, out_share, p=PARAMS):
    """Vectors for `managers` and for `warm` (stocks with holdings history) + `cold` (new listings).
    Everything is fitted on warm stocks only; a cold stock's vector uses only its own text."""
    warm, cold = list(warm), list(cold)
    ids = warm + cold
    E = ext.set_index("stock_id").loc[ids]
    X = np.hstack([np.stack(E["emb_" + k].to_numpy()) for k in p["emb"]])
    mu = X[:len(warm)].mean(0)
    _, _, Vt = np.linalg.svd(X[:len(warm)] - mu, full_matrices=False)
    Z = (X - mu) @ Vt[:p["kc"]].T                       # content coordinates, all stocks
    Zw = Z[:len(warm)]

    H = holdings_matrix(hv, managers, warm, p["decay"])
    Ucont = H @ Zw / np.maximum(H.sum(1, keepdims=True), 1e-9)   # holdings centroid
    Ucont[H.sum(1) == 0] = Zw.mean(0) + 1e-3

    B = (H > 0).astype(float) + p["adds_w"] * adds_matrix(hv, managers, warm, p["decay"])
    Uu, s, Vt2 = np.linalg.svd(B, full_matrices=False)
    kf = p["kf"]
    P = Uu[:, :kf] * np.sqrt(s[:kf])
    Q = Vt2[:kf].T * np.sqrt(s[:kf])
    G = np.linalg.solve(Zw.T @ Zw + p["ridge"] * np.eye(p["kc"]), Zw.T @ Q)
    Vf = np.vstack([Q, Z[len(warm):] @ G])

    z = appetite(hv, fv, c, managers, warm, out_share, p["prior"])
    status = c.set_index("stock_id").status.reindex(ids).to_numpy()
    newflag = np.where(status != "established", p["eta"], 0.0)

    U = np.hstack([unit(Ucont), unit(P), (p["kappa"] * z)[:, None]])
    V = np.hstack([unit(Z), unit(Vf), newflag[:, None]])
    return pd.DataFrame(U, index=managers), pd.DataFrame(V, index=ids)


def main():
    d = os.path.join(HERE, "data")
    h = pd.read_csv(os.path.join(d, "holdings.csv"), dtype={"manager_id": str, "stock_id": str})
    f = pd.read_csv(os.path.join(d, "filings.csv"), dtype=str)
    c = pd.read_csv(os.path.join(d, "companies.csv"), dtype=str)
    m = pd.read_csv(os.path.join(d, "manager_info.csv"), dtype={"manager_id": str})
    ext = pd.read_parquet(os.path.join(HERE, "external.parquet"))

    hv = h[h.filing_date <= CUTOFF]
    fv = f[f.filing_date <= CUTOFF]
    warm = c[(c.status == "established") | (c.listing_date <= "2025-12-31")].stock_id.tolist()
    cold = c[c.status == "ipo_2026"].stock_id.tolist()
    mi = m.set_index("manager_id")
    out_share = (mi.total_positions_dec2025 - mi.positions_in_197_stocks_dec2025 + 1) / (mi.total_positions_dec2025 + 1)

    U, V = build_vectors(hv, fv, c, ext, m.manager_id.tolist(), warm, cold, out_share)
    cols = [f"d{j}" for j in range(1, K + 1)]
    V = V.loc[c.stock_id]
    S = pd.DataFrame(V.to_numpy(), columns=cols); S.insert(0, "stock_id", c.stock_id.to_numpy())
    M = pd.DataFrame(U.to_numpy(), columns=cols); M.insert(0, "manager_id", U.index.to_numpy())
    assert np.isfinite(S[cols].to_numpy()).all() and np.isfinite(M[cols].to_numpy()).all()
    S.to_csv(os.path.join(HERE, "stocks.csv"), index=False, float_format="%.8f")
    M.to_csv(os.path.join(HERE, "managers.csv"), index=False, float_format="%.8f")
    print(f"wrote stocks.csv ({len(S)} rows) and managers.csv ({len(M)} rows)")


if __name__ == "__main__":
    main()
