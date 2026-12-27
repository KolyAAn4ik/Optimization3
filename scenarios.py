"""
Сценарии для MILP:
1. Базовый (D=100).
2. Дефицитный: D=130 (рост спроса +30%) — требуется больше каналов.
3. Стрессовый: D=150 + отказ самого загруженного канала.
"""
import json
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

with open("data_variant15.json", encoding="utf-8") as f:
    d = json.load(f)
nodes = d["nodes"]; edges = d["edges"]
S = d["meta"]["source"]; T = d["meta"]["sink"]
D0 = d["meta"]["demand"]
N = len(nodes); E = len(edges)
n_var = 2 * E

def ix(e): return e
def iy(e): return E + e

def solve_milp(D, exclude=None, cap_scale=1.0, fixed_scale=1.0):
    """Решает MILP с заданным спросом D. exclude — id канала для удаления."""
    kept = [e for e in range(E) if e != exclude]
    n = len(kept)
    nv = 2*n
    def IX(k): return k
    def IY(k): return n + k

    c = np.zeros(nv)
    for k, e in enumerate(kept):
        c[IX(k)] = edges[e]["variable_cost"]
        c[IY(k)] = edges[e]["fixed_cost"] * fixed_scale

    rows, cols, vals, lbs, ubs = [], [], [], [], []
    r = 0
    # Баланс
    for v in nodes:
        if v in (S, T): continue
        for k, e in enumerate(kept):
            if edges[e]["v"] == v: rows.append(r); cols.append(IX(k)); vals.append(1.0)
            if edges[e]["u"] == v: rows.append(r); cols.append(IX(k)); vals.append(-1.0)
        lbs.append(0.0); ubs.append(0.0); r += 1
    # Источник
    for k, e in enumerate(kept):
        if edges[e]["u"] == S: rows.append(r); cols.append(IX(k)); vals.append(1.0)
        if edges[e]["v"] == S: rows.append(r); cols.append(IX(k)); vals.append(-1.0)
    lbs.append(D); ubs.append(D); r += 1
    # Сток
    for k, e in enumerate(kept):
        if edges[e]["v"] == T: rows.append(r); cols.append(IX(k)); vals.append(1.0)
        if edges[e]["u"] == T: rows.append(r); cols.append(IX(k)); vals.append(-1.0)
    lbs.append(D); ubs.append(D); r += 1
    # big-M
    for k, e in enumerate(kept):
        rows.append(r); cols.append(IX(k)); vals.append(1.0)
        rows.append(r); cols.append(IY(k)); vals.append(-edges[e]["capacity"]*cap_scale)
        lbs.append(-np.inf); ubs.append(0.0); r += 1

    A = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
    integ = np.array([0]*n + [1]*n)
    lo = np.zeros(nv)
    hi = np.concatenate([[edges[e]["capacity"]*cap_scale for e in kept], [1.0]*n])
    res = milp(c=c, constraints=LinearConstraint(A, lbs, ubs),
               integrality=integ, bounds=Bounds(lo, hi),
               options={"disp": False, "mip_rel_gap": 0.0, "time_limit": 30})
    if res.status != 0:
        return None, None, None, res.status
    x = res.x[:n]; y = res.x[n:]
    opened = [kept[k] for k in range(n) if y[k] > 0.5]
    return res.fun, opened, (x, y, kept), res.status

# 1) Базовый
z0, opened0, (x0, y0, kept0), st0 = solve_milp(D0)
print(f"Базовый (D={D0}): obj={z0:.2f}, открыто={len(opened0)} каналов")

# 2) Дефицитный: D +30%
D1 = D0 * 1.3
z1, opened1, _, _ = solve_milp(D1)
print(f"Дефицитный (D={D1:.0f}): obj={z1:.2f}, открыто={len(opened1)} каналов")

# 3) Стрессовый: D=150 + отказ самого загруженного канала
# Найдём самый загруженный канал в базовом
sol = pd.read_csv("solution.csv")
most_loaded = sol.loc[sol["x (поток)"].idxmax(), "id"]
print(f"Самый загруженный канал (базовый): id={most_loaded}")
D2 = D0 * 1.5
z2, opened2, _, _ = solve_milp(D2, exclude=int(most_loaded))
if z2 is None:
    print(f"Стрессовый (D={D2:.0f}, отказ {most_loaded}): INFEASIBLE")
else:
    print(f"Стрессовый: obj={z2:.2f}, открыто={len(opened2)}")

# Таблица
rows = [
    {"сценарий": f"базовый (D={D0:.0f})", "obj": round(z0, 2),
     "открыто": len(opened0), "открытые id": ",".join(map(str, opened0))},
    {"сценарий": f"дефицитный (D={D1:.0f})", "obj": round(z1, 2) if z1 else None,
     "открыто": len(opened1) if opened1 else None,
     "открытые id": ",".join(map(str, opened1)) if opened1 else ""},
    {"сценарий": f"стрессовый (D={D2:.0f}, отказ {most_loaded})",
     "obj": round(z2, 2) if z2 else None,
     "открыто": len(opened2) if opened2 else None,
     "открытые id": ",".join(map(str, opened2)) if opened2 else ""}
]
df = pd.DataFrame(rows)
df.to_csv("scenarios.csv", index=False)
print("\n=== Сценарный анализ ===")
print(df.to_string(index=False))