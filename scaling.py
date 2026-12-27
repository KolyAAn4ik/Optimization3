"""
Кривая «время решения / MIP gap» при росте масштаба.
Генерируем сети с 10, 20, 40 узлами (тот же seed) и решаем MILP.
"""
import numpy as np
import pandas as pd
import time
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

def make_instance(N_NODES, seed=10202):
    rng = np.random.default_rng(seed)
    S, T = 0, N_NODES - 1
    possible = [(i, j) for i in range(N_NODES) for j in range(i+1, N_NODES)]
    chain = [(i, i+1) for i in range(N_NODES-1)]
    remaining = [e for e in possible if e not in chain]
    rng.shuffle(remaining)
    extra = remaining[:max(0, 2*N_NODES - len(chain))]
    edges = sorted(chain + extra)
    return {
        "N": N_NODES, "S": S, "T": T,
        "edges": [{"u": u, "v": v,
                   "fixed_cost": float(rng.integers(200, 800)),
                   "variable_cost": float(rng.integers(1, 8)),
                   "capacity": float(rng.integers(60, 150))}
                  for (u, v) in edges]
    }

def solve(inst, D=100):
    E = len(inst["edges"]); N = inst["N"]
    nv = 2*E
    c = np.zeros(nv)
    for e in range(E):
        c[e] = inst["edges"][e]["variable_cost"]
        c[E+e] = inst["edges"][e]["fixed_cost"]
    rows, cols, vals, lbs, ubs = [], [], [], [], []
    r = 0
    for v in range(N):
        if v in (inst["S"], inst["T"]): continue
        for e in range(E):
            if inst["edges"][e]["v"] == v: rows.append(r); cols.append(e); vals.append(1.0)
            if inst["edges"][e]["u"] == v: rows.append(r); cols.append(e); vals.append(-1.0)
        lbs.append(0.0); ubs.append(0.0); r += 1
    for e in range(E):
        if inst["edges"][e]["u"] == inst["S"]: rows.append(r); cols.append(e); vals.append(1.0)
        if inst["edges"][e]["v"] == inst["S"]: rows.append(r); cols.append(e); vals.append(-1.0)
    lbs.append(D); ubs.append(D); r += 1
    for e in range(E):
        if inst["edges"][e]["v"] == inst["T"]: rows.append(r); cols.append(e); vals.append(1.0)
        if inst["edges"][e]["u"] == inst["T"]: rows.append(r); cols.append(e); vals.append(-1.0)
    lbs.append(D); ubs.append(D); r += 1
    for e in range(E):
        rows.append(r); cols.append(e); vals.append(1.0)
        rows.append(r); cols.append(E+e); vals.append(-inst["edges"][e]["capacity"])
        lbs.append(-np.inf); ubs.append(0.0); r += 1
    A = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
    integ = np.array([0]*E + [1]*E)
    lo = np.zeros(nv)
    hi = np.concatenate([[inst["edges"][e]["capacity"] for e in range(E)], [1.0]*E])
    t0 = time.time()
    res = milp(c=c, constraints=LinearConstraint(A, lbs, ubs),
               integrality=integ, bounds=Bounds(lo, hi),
               options={"disp": False, "mip_rel_gap": 0.05, "time_limit": 30})
    elapsed = time.time() - t0
    return res, elapsed

rows = []
for N in [10, 20, 40]:
    inst = make_instance(N)
    res, elapsed = solve(inst)
    gap = (res.mip_gap if hasattr(res, "mip_gap") and res.mip_gap is not None else 0.0) * 100
    rows.append({"N_nodes": N, "n_edges": len(inst["edges"]),
                 "time_s": round(elapsed, 2), "gap_%": round(gap, 2),
                 "status": res.status})

df = pd.DataFrame(rows)
df.to_csv("scaling.csv", index=False)
print(df.to_string(index=False))