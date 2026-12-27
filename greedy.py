"""
Жадная эвристика: на каждом шаге добавляем канал с минимальным
отношением fixed_cost / пропускная способность (или минимальной
стоимостью на единицу), пока не достигнем D или не кончатся каналы.
Затем решаем LP по потокам на выбранных каналах.
"""
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
import networkx as nx

with open("data_variant15.json", encoding="utf-8") as f:
    d = json.load(f)
nodes = d["nodes"]; edges = d["edges"]
S = d["meta"]["source"]; T = d["meta"]["sink"]
D = d["meta"]["demand"]
N = len(nodes); E = len(edges)

def solve_flow(selected):
    """LP по потокам на выбранных каналах (y_e=1)."""
    sel = sorted(selected)
    n = len(sel)
    c = np.array([edges[e]["variable_cost"] for e in sel])
    rows, cols, vals, lbs, ubs = [], [], [], [], []
    r = 0
    for v in nodes:
        if v in (S, T): continue
        for k, e in enumerate(sel):
            if edges[e]["v"] == v: rows.append(r); cols.append(k); vals.append(1.0)
            if edges[e]["u"] == v: rows.append(r); cols.append(k); vals.append(-1.0)
        lbs.append(0.0); ubs.append(0.0); r += 1
    for k, e in enumerate(sel):
        if edges[e]["u"] == S: rows.append(r); cols.append(k); vals.append(1.0)
        if edges[e]["v"] == S: rows.append(r); cols.append(k); vals.append(-1.0)
    lbs.append(D); ubs.append(D); r += 1
    for k, e in enumerate(sel):
        if edges[e]["v"] == T: rows.append(r); cols.append(k); vals.append(1.0)
        if edges[e]["u"] == T: rows.append(r); cols.append(k); vals.append(-1.0)
    lbs.append(D); ubs.append(D); r += 1
    A = coo_matrix((vals, (rows, cols)), shape=(r, n)).tocsr()
    res = linprog(c, A_eq=A, b_eq=np.array(lbs),
                  bounds=[(0, edges[e]["capacity"]) for e in sel],
                  method="highs")
    return res

# Жадный отбор: сортируем каналы по (fixed + var*D)/cap и добавляем,
# пока LP не станет feasible.
score = sorted(range(E),
               key=lambda e: (edges[e]["fixed_cost"] + edges[e]["variable_cost"]*D)
                             / edges[e]["capacity"])
selected = []
for e in score:
    selected.append(e)
    res = solve_flow(selected)
    if res.status == 0:
        break

x_g = res.x
y_g = np.zeros(E)
for k, e in enumerate(selected):
    y_g[e] = 1

obj_greedy = sum(edges[e]["fixed_cost"]*y_g[e] + edges[e]["variable_cost"]*(x_g[selected.index(e)] if e in selected else 0)
                 for e in range(E))

sol = pd.read_csv("solution.csv")
obj_milp = sol["затраты"].sum()
gap = (obj_greedy - obj_milp) / obj_milp * 100

print("=== Жадная эвристика ===")
print(f"Открыто каналов: {len(selected)}")
print(f"objective = {obj_greedy:.2f}")
print(f"зазор к MILP: {gap:.2f}%")

rows = [
    {"метод": "MILP (HiGHS)", "obj": round(obj_milp, 2), "зазор, %": 0.0},
    {"метод": "жадная эвристика", "obj": round(obj_greedy, 2),
     "зазор, %": round(gap, 2)}
]
pd.DataFrame(rows).to_csv("greedy_comparison.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))