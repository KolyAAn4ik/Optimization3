"""
Показать, что происходит при неоправданно большом big-M.
Берём big-M = 10 * cap_e и сравниваем LP-релаксацию и время MILP
с естественным big-M = cap_e.
"""
import json
import numpy as np
import pandas as pd
from scipy.optimize import milp, linprog, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

with open("data_variant15.json", encoding="utf-8") as f:
    d = json.load(f)
nodes = d["nodes"]; edges = d["edges"]
S = d["meta"]["source"]; T = d["meta"]["sink"]
D = d["meta"]["demand"]
N = len(nodes); E = len(edges)
nv = 2*E

def solve(bigM_scale):
    c = np.zeros(nv)
    for e in range(E):
        c[e] = edges[e]["variable_cost"]
        c[E+e] = edges[e]["fixed_cost"]
    rows, cols, vals, lbs, ubs = [], [], [], [], []
    r = 0
    for v in nodes:
        if v in (S, T): continue
        for e in range(E):
            if edges[e]["v"] == v: rows.append(r); cols.append(e); vals.append(1.0)
            if edges[e]["u"] == v: rows.append(r); cols.append(e); vals.append(-1.0)
        lbs.append(0.0); ubs.append(0.0); r += 1
    for e in range(E):
        if edges[e]["u"] == S: rows.append(r); cols.append(e); vals.append(1.0)
        if edges[e]["v"] == S: rows.append(r); cols.append(e); vals.append(-1.0)
    lbs.append(D); ubs.append(D); r += 1
    for e in range(E):
        if edges[e]["v"] == T: rows.append(r); cols.append(e); vals.append(1.0)
        if edges[e]["u"] == T: rows.append(r); cols.append(e); vals.append(-1.0)
    lbs.append(D); ubs.append(D); r += 1
    for e in range(E):
        rows.append(r); cols.append(e); vals.append(1.0)
        rows.append(r); cols.append(E+e); vals.append(-edges[e]["capacity"] * bigM_scale)
        lbs.append(-np.inf); ubs.append(0.0); r += 1
    A = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
    integ = np.array([0]*E + [1]*E)
    lo = np.zeros(nv)
    hi = np.concatenate([[edges[e]["capacity"]*bigM_scale for e in range(E)], [1.0]*E])
    res = milp(c=c, constraints=LinearConstraint(A, lbs, ubs),
               integrality=integ, bounds=Bounds(lo, hi),
               options={"disp": False, "mip_rel_gap": 0.0, "time_limit": 30})
    # LP-релаксация
    integ_lp = np.zeros(nv)
    res_lp = milp(c=c, constraints=LinearConstraint(A, lbs, ubs),
                  integrality=integ_lp, bounds=Bounds(lo, hi),
                  options={"disp": False})
    return res, res_lp

for scale in [1.0, 10.0, 100.0]:
    r_m, r_lp = solve(scale)
    gap = (r_m.fun - r_lp.fun) / r_m.fun * 100 if r_m.fun else 0
    print(f"bigM×{scale:5.0f}: MILP={r_m.fun:.2f}  LP={r_lp.fun:.2f}  gap={gap:.2f}%")