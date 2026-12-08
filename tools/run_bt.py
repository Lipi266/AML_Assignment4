import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from hw4eval import *
import vecmodel
ext = pd.read_parquet(os.path.join(ROOT, "external.parquet"))
h, f, c, m = load()
p = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
def build(hv, fv, listed, cold, scen):
    return vecmodel.fit(hv, fv, c, ext, m.manager_id.tolist(), listed, cold, p)
t = time.time()
r = [evaluate(build, s) for s in ["A", "B"]]
print(p, "time", round(time.time() - t, 1))
