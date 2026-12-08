"""Hybrid cosine factor model: free investor vectors, stock vectors = content tower (+ residual for
stocks with holdings history). logit P(hold) = gamma * cos(u_i, v_s) + b. Fit only on data visible at
the decision date; cold listings get content-tower vectors only."""
import numpy as np, pandas as pd, torch

K = 16


def sic_division(sic):
    s = int(sic)
    if s < 1000: return "agri"
    if s < 1500: return "mining"
    if s < 1800: return "construction"
    if s < 4000:
        if 2830 <= s <= 2836 or 3840 <= s <= 3851 or s == 3826 or s == 3829: return "health_mfg"
        if 3570 <= s <= 3579 or 3660 <= s <= 3699 or 3670 <= s <= 3679: return "tech_hw"
        return "manufacturing"
    if s < 5000:
        if 4900 <= s < 5000: return "utilities"
        return "transport_comm"
    if s < 5200: return "wholesale"
    if s < 6000: return "retail"
    if s < 6100: return "banks"
    if s < 6800: return "finance_other"
    if s < 7000: return "holding_reit"
    if 7370 <= s <= 7379: return "software"
    if 8000 <= s <= 8099: return "health_services"
    return "services"


DIVS = ["agri", "mining", "construction", "health_mfg", "tech_hw", "manufacturing", "utilities", "transport_comm",
        "wholesale", "retail", "banks", "finance_other", "holding_reit", "software", "health_services", "services"]


def content_features(ext, c, warm_ids, emb="bge", n_pca=24):
    """Content matrix for every stock; PCA fitted on warm stocks only."""
    e = ext.set_index("stock_id").reindex(c.stock_id)
    X = np.stack(e["emb_" + emb].to_numpy())
    w = np.isin(c.stock_id, warm_ids)
    mu = X[w].mean(0)
    _, _, Vt = np.linalg.svd(X[w] - mu, full_matrices=False)
    Z = (X - mu) @ Vt[:n_pca].T
    Z = Z / Z[w].std(0)
    D = np.array([[sic_division(s) == d for d in DIVS] for s in e.sic], float)
    new = (c.status.to_numpy() != "established").astype(float)[:, None]
    foreign = e.foreign_filer.to_numpy(float)[:, None]
    F = np.hstack([np.ones((len(c), 1)), new, foreign, D, Z])
    return pd.DataFrame(F, index=c.stock_id)


def observations(hv, fv, c, ipo_weight=3.0):
    """(manager, stock, quarter, y, weight) for every filer x listed stock x visible quarter."""
    lst = c.set_index("stock_id").listing_date
    held = set(zip(hv.manager_id, hv.stock_id, hv.quarter_end))
    rows = []
    for q in sorted(fv.quarter_end.unique()):
        filers = fv[fv.quarter_end == q].manager_id.unique()
        stocks = [s for s in c.stock_id if pd.isna(lst[s]) or lst[s] <= q]
        for mgr in filers:
            for s in stocks:
                rows.append((mgr, s, q, (mgr, s, q) in held))
    ob = pd.DataFrame(rows, columns=["manager_id", "stock_id", "quarter_end", "y"])
    is_new = ob.stock_id.map(c.set_index("stock_id").status) != "established"
    qs = sorted(ob.quarter_end.unique())
    rec = ob.quarter_end.map({q: 0.7 ** (len(qs) - 1 - i) for i, q in enumerate(qs)})
    ob["w"] = rec * np.where(is_new, ipo_weight, 1.0)
    return ob


def fit(hv, fv, c, ext, managers, warm, cold, p):
    torch.manual_seed(p.get("seed", 0)); np.random.seed(p.get("seed", 0))
    F = content_features(ext, c, warm, p.get("emb", "bge"), p.get("n_pca", 24))
    ob = observations(hv, fv, c[c.stock_id.isin(warm)], p.get("ipo_weight", 3.0))
    mi = {m: i for i, m in enumerate(managers)}
    si = {s: i for i, s in enumerate(warm)}
    I = torch.tensor(ob.manager_id.map(mi).to_numpy()); S = torch.tensor(ob.stock_id.map(si).to_numpy())
    Y = torch.tensor(ob.y.to_numpy(), dtype=torch.float32); Wt = torch.tensor(ob.w.to_numpy(), dtype=torch.float32)
    Xw = torch.tensor(F.loc[warm].to_numpy(), dtype=torch.float32)
    U = torch.nn.Parameter(0.1 * torch.randn(len(managers), K))
    W = torch.nn.Parameter(0.1 * torch.randn(Xw.shape[1], K))
    R = torch.nn.Parameter(torch.zeros(len(warm), K))
    g = torch.nn.Parameter(torch.tensor(5.0)); b = torch.nn.Parameter(torch.tensor(-3.0))
    opt = torch.optim.Adam([U, W, R, g, b], lr=p.get("lr", 0.03))
    drop = p.get("drop", 0.5)
    for ep in range(p.get("epochs", 400)):
        opt.zero_grad()
        mask = (torch.rand(len(warm), 1) > drop).float()
        V = Xw @ W + mask * R
        cos = torch.nn.functional.cosine_similarity(U[I], V[S], dim=1)
        loss = (Wt * torch.nn.functional.binary_cross_entropy_with_logits(g * cos + b, Y, reduction="none")).sum() / Wt.sum()
        loss = loss + p.get("l2_u", 1e-3) * (U ** 2).sum(1).mean() + p.get("l2_w", 1e-3) * (W ** 2).sum() \
            + p.get("l2_r", 1e-2) * (R ** 2).sum(1).mean()
        loss.backward(); opt.step()
    with torch.no_grad():
        Vw = (Xw @ W + R).numpy()
        Xc = torch.tensor(F.loc[cold].to_numpy(), dtype=torch.float32) if cold else torch.zeros(0, Xw.shape[1])
        Vc = (Xc @ W).numpy()
    Udf = pd.DataFrame(U.detach().numpy(), index=managers)
    Vdf = pd.DataFrame(np.vstack([Vw, Vc]), index=list(warm) + list(cold))
    return Udf, Vdf
