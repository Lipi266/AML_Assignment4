"""Build external.parquet: SIC codes, filing provenance, business text and local embeddings of it
from approved models at pinned revisions."""
import json, os, sys
import numpy as np, pandas as pd, torch
from sentence_transformers import SentenceTransformer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUB, DOCS, BUS = sys.argv[1], sys.argv[2], sys.argv[3]
MODELS = {
    "bge": ("BAAI/bge-base-en-v1.5", "70e8c52057794ed37381f7da00a03097927500a7", ""),
    "mpnet": ("sentence-transformers/all-mpnet-base-v2", "5681fe04da6e48e851d5dd1af673670cdb299753", ""),
    "e5": ("intfloat/e5-large-v2", "b322e09026e4ea05f42beadf4d661fb4e101d311", "passage: "),
}
torch.manual_seed(0)
c = pd.read_csv(os.path.join(ROOT, "data", "companies.csv"), dtype=str)
src = pd.read_csv(os.path.join(DOCS, "_sources.csv"), dtype=str)
bus = pd.read_csv(BUS, dtype=str)
rows = []
for _, r in c.iterrows():
    d = json.load(open(os.path.join(SUB, f"{int(r.sec_cik):010d}.json")))
    rows.append(dict(stock_id=r.stock_id, sic=int(d["sic"]), sic_description=d["sicDescription"],
                     state_of_incorporation=d.get("stateOfIncorporation") or ""))
ext = pd.DataFrame(rows).merge(src.rename(columns={"form": "doc_form", "filing_date": "doc_filing_date", "url": "doc_url"}), on="stock_id")
ext = ext.merge(bus, on="stock_id")
ext["foreign_filer"] = ext.doc_form.str.startswith(("F-", "20-F", "40-F")).astype(int)


def chunks(text, n=200):
    w = text.split()
    return [" ".join(w[i:i + n]) for i in range(0, max(len(w), 1), n)][:4]


for key, (repo, rev, prefix) in MODELS.items():
    model = SentenceTransformer(repo, revision=rev, device="cpu")
    model.max_seq_length = 512
    embs = []
    for _, r in ext.iterrows():
        parts = [prefix + f"{r.sic_description}. " + ch for ch in chunks(r.business_text)]
        e = model.encode(parts, normalize_embeddings=True, batch_size=8)
        v = e.mean(0)
        embs.append((v / np.linalg.norm(v)).astype(np.float32).tolist())
    ext[f"emb_{key}"] = embs
    print("embedded with", key, flush=True)
ext.to_parquet(os.path.join(ROOT, "external.parquet"), index=False)
print(ext.drop(columns=[c for c in ext.columns if c.startswith("emb_")]).head())
print(os.path.getsize(os.path.join(ROOT, "external.parquet")) / 1e6, "MB")
