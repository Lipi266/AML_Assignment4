"""Block construction: content block (PCA of text embeddings; investors = weighted centroid of their
holdings) + collaborative block (SVD of the holdings matrix; cold listings predicted from content)."""
import numpy as np, pandas as pd


def text_matrix(ext, ids, emb):
    E = ext.set_index("stock_id").loc[ids]
    if isinstance(emb, str):
        emb = [emb]
    return np.hstack([np.stack(E["emb_" + k].to_numpy()) for k in emb])


def holdings_matrix(hv, managers, stocks, decay=0.5):
    qs = sorted(hv.quarter_end.unique())
    M = np.zeros((len(managers), len(stocks)))
    mi = {x: i for i, x in enumerate(managers)}; si = {x: i for i, x in enumerate(stocks)}
    for k, q in enumerate(qs):
        w = decay ** (len(qs) - 1 - k)
        hq = hv[(hv.quarter_end == q) & hv.stock_id.isin(si)]
        A = np.zeros_like(M)
        A[hq.manager_id.map(mi).to_numpy(), hq.stock_id.map(si).to_numpy()] = 1
        M = np.maximum(M, w * A)
    return M


def propensity(hv, fv, c, managers, warm, mgr_totals, p):
    """Investor appetite for new listings: smoothed share of (listing, quarter) chances taken, blended
    with the share of the investor's whole 13F book that lies outside the 197 widely held stocks."""
    lst = c.set_index("stock_id").listing_date
    new = [s for s in warm if isinstance(lst.get(s), str)]
    z_parts = []
    if new:
        took = hv[hv.stock_id.isin(new)].groupby("manager_id").size().reindex(managers).fillna(0)
        chances = pd.Series(0.0, index=managers)
        for q in fv.quarter_end.unique():
            n_av = sum(lst[s] <= q for s in new)
            filed = fv[fv.quarter_end == q].manager_id.unique()
            chances[chances.index.isin(filed)] += n_av
        prior = p.get("prop_prior", 2.0)
        base = took.sum() / max(chances.sum(), 1)
        rate = (took + prior * base) / (chances + prior)
        z_parts.append((np.log(rate) - np.log(rate).mean()) / np.log(rate).std() * p.get("w_hist", 1.0))
    if mgr_totals is not None and p.get("w_out", 1.0) > 0:
        out = mgr_totals.reindex(managers)
        zz = np.log(out.fillna(out.median()))
        z_parts.append((zz - zz.mean()) / zz.std() * p.get("w_out", 1.0))
    if not z_parts:
        return np.zeros(len(managers))
    z = sum(z_parts)
    return ((z - z.mean()) / z.std()).to_numpy()


def adds_matrix(hv, managers, stocks, decay=0.5):
    """1 where a position appeared in a quarter after being absent in the previous visible quarter."""
    qs = sorted(hv.quarter_end.unique())
    mi = {x: i for i, x in enumerate(managers)}; si = {x: i for i, x in enumerate(stocks)}
    A = np.zeros((len(managers), len(stocks)))
    prev = None
    for k, q in enumerate(qs):
        hq = hv[(hv.quarter_end == q) & hv.stock_id.isin(si)]
        cur = set(zip(hq.manager_id, hq.stock_id))
        if prev is not None:
            w = decay ** (len(qs) - 1 - k)
            for mg, st in cur - prev:
                A[mi[mg], si[st]] = max(A[mi[mg], si[st]], w)
        prev = cur
    return A


def learn_metric(Xall, Xw, H, p, kc):
    """Learn a linear map text -> kc dims so that cos(leave-one-out holdings centroid, stock) predicts
    holding. Initialised at PCA; only the map (and a logistic scale/offset) are learned."""
    import torch
    torch.manual_seed(0)
    npc = p.get("metric_pca", 64)
    _, _, Vt = np.linalg.svd(Xw, full_matrices=False)
    B0 = Vt[:npc].T
    Xp = torch.tensor(Xw @ B0, dtype=torch.float32)
    Hb = torch.tensor((H > 0).astype(float), dtype=torch.float32)
    Wt = torch.tensor(np.where(H > 0, H, 1.0), dtype=torch.float32)
    P = torch.nn.Parameter(torch.eye(npc)[:, :kc].clone())
    g = torch.nn.Parameter(torch.tensor(5.0)); b = torch.nn.Parameter(torch.tensor(-2.0))
    opt = torch.optim.Adam([P, g, b], lr=p.get("metric_lr", 0.01))
    n = Hb.sum(1, keepdim=True)
    for _ in range(p.get("metric_epochs", 300)):
        opt.zero_grad()
        C = Xp @ P
        S = Hb @ C                                               # investors x k
        loo = (S[:, None, :] - Hb[:, :, None] * C[None, :, :]) / (n[:, :, None] - Hb[:, :, None]).clamp(min=1)
        cos = torch.nn.functional.cosine_similarity(loo, C[None, :, :].expand_as(loo), dim=2)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(g * cos + b, Hb)
        loss = loss + p.get("metric_l2", 1e-3) * ((P - torch.eye(npc)[:, :kc]) ** 2).sum()
        loss.backward(); opt.step()
    return (Xall @ B0) @ P.detach().numpy()


def build(hv, c, ext, managers, warm, cold, p, fv=None, mgr_totals=None):
    warm, cold = list(warm), list(cold)
    allids = warm + cold
    X = text_matrix(ext, allids, p.get("emb", "bge"))
    if p.get("w_sic", 0):
        from vecmodel import sic_division, DIVS
        sic = ext.set_index("stock_id").sic.reindex(allids)
        D = np.array([[sic_division(x) == d for d in DIVS] for x in sic], float)
        X = np.hstack([X / np.linalg.norm(X, axis=1, keepdims=True), p["w_sic"] * D / np.sqrt(2)])
    Xw = X[:len(warm)]
    mu = Xw.mean(0)
    _, sv, Vt = np.linalg.svd(Xw - mu, full_matrices=False)
    kc = p.get("kc", 16)
    Z = (X - mu) @ Vt[:kc].T
    if p.get("whiten", 0):
        Z = Z / (sv[:kc] / np.sqrt(len(warm))) ** p["whiten"]
    Zw = Z[:len(warm)]
    H = holdings_matrix(hv, managers, warm, p.get("decay", 0.5))
    if p.get("metric", 0):
        Z = learn_metric(X - mu, Xw - mu, H, p, kc)
        Zw = Z[:len(warm)]
    if p.get("val_beta", 0):
        lastq = hv.quarter_end.max()
        hq = hv[(hv.quarter_end == lastq) & hv.stock_id.isin(warm)]
        Vv = hq.pivot_table(index="manager_id", columns="stock_id", values="value_usd", aggfunc="sum").reindex(index=managers, columns=warm).fillna(0).to_numpy()
        share = Vv / np.maximum(Vv.sum(1, keepdims=True), 1)
        Hval = np.where(share > 0, (share * len(warm)) ** p["val_beta"], 0)
        H_cent = np.maximum(H * (H < 1), Hval)  # last quarter by value, earlier quarters as before
    else:
        H_cent = H
    pop = (H > 0).sum(0)
    sw = 1.0 / (1.0 + pop) ** p.get("alpha", 0.0)
    status = c.set_index("stock_id").status.reindex(warm).to_numpy()
    sw = sw * np.where(status != "established", p.get("ipo_w", 1.0), 1.0)
    Hw = H_cent * sw
    Ucont = Hw @ Zw / np.maximum(Hw.sum(1, keepdims=True), 1e-9)
    Ucont[Hw.sum(1) == 0] = Zw.mean(0) + 1e-3
    blocks_u, blocks_v = [], []
    def unit(A):
        return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    blocks_u.append(unit(Ucont) * p.get("w_cont", 1.0)); blocks_v.append(unit(Z) * p.get("w_cont", 1.0))
    kf = p.get("kf", 0)
    if kf:
        B = (H > 0).astype(float) if p.get("cf_binary", 1) else H.copy()
        if p.get("adds_w", 0):
            B = B + p["adds_w"] * adds_matrix(hv, managers, warm, p.get("decay", 0.5))
        Bc = B - B.mean(0) * p.get("center_cf", 0)
        Uu, s, Vt2 = np.linalg.svd(Bc, full_matrices=False)
        P = Uu[:, :kf] * s[:kf] ** 0.5; Q = Vt2[:kf].T * s[:kf] ** 0.5
        # cold: ridge from content Z to Q
        lam = p.get("ridge", 10.0)
        G = np.linalg.solve(Zw.T @ Zw + lam * np.eye(kc), Zw.T @ Q)
        Qc = Z[len(warm):] @ G
        Vf = np.vstack([Q, Qc])
        blocks_u.append(unit(P) * p.get("w_cf", 1.0)); blocks_v.append(unit(Vf) * p.get("w_cf", 1.0))
    U = np.hstack(blocks_u); V = np.hstack(blocks_v)
    if p.get("kappa", 0):
        z = propensity(hv, fv, c, managers, warm, mgr_totals, p)
        status = c.set_index("stock_id").status.reindex(allids).to_numpy()
        newflag = np.where(status != "established", 1.0, p.get("est_new", 0.0))
        U = np.hstack([U[:, :-1] if p.get("replace_last", 0) else U, (p["kappa"] * z + p.get("rho0", 0.0))[:, None]])
        V = np.hstack([V[:, :-1] if p.get("replace_last", 0) else V, (p.get("eta", 1.0) * newflag)[:, None]])
    return pd.DataFrame(U, index=managers), pd.DataFrame(V, index=allids)
