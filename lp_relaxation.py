"""
LP-релаксация: то же, но y_e in [0,1] (непрерывные).
Сравниваем целевую с MILP — получаем интегральный зазор.
"""
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

with open("data_variant15.json", encoding="utf-8") as f:
    d = json.load(f)
nodes = d["nodes"]; edges = d["edges"]
S = d["meta"]["source"]; T = d["meta"]["sink"]
D = d["meta"]["demand"]
N = len(nodes); E = len(edges)
n_var = 2 * E

def ix(e): return e
def iy(e): return E + e

c = np.zeros(n_var)
for e in range(E):
    c[ix(e)] = edges[e]["variable_cost"]
    c[iy(e)] = edges[e]["fixed_cost"]

# Те же ограничения, что в model.py
rows, cols, vals, b_ub = [], [], [], []
r = 0
A_eq_rows, A_eq_cols, A_eq_vals, b_eq = [], [], [], []

# Баланс (равенства)
for v in nodes:
    if v in (S, T): continue
    for e in range(E):
        if edges[e]["v"] == v: A_eq_rows.append(r); A_eq_cols.append(ix(e)); A_eq_vals.append(1.0)
        if edges[e]["u"] == v: A_eq_rows.append(r); A_eq_cols.append(ix(e)); A_eq_vals.append(-1.0)
    b_eq.append(0.0); r += 1

for e in range(E):
    if edges[e]["u"] == S: A_eq_rows.append(r); A_eq_cols.append(ix(e)); A_eq_vals.append(1.0)
    if edges[e]["v"] == S: A_eq_rows.append(r); A_eq_cols.append(ix(e)); A_eq_vals.append(-1.0)
b_eq.append(D); r += 1

for e in range(E):
    if edges[e]["v"] == T: A_eq_rows.append(r); A_eq_cols.append(ix(e)); A_eq_vals.append(1.0)
    if edges[e]["u"] == T: A_eq_rows.append(r); A_eq_cols.append(ix(e)); A_eq_vals.append(-1.0)
b_eq.append(D); r += 1

# big-M: x_e - cap_e * y_e <= 0
r2 = 0
for e in range(E):
    rows.append(r2); cols.append(ix(e)); vals.append(1.0)
    rows.append(r2); cols.append(iy(e)); vals.append(-edges[e]["capacity"])
    b_ub.append(0.0); r2 += 1

A_eq = coo_matrix((A_eq_vals, (A_eq_rows, A_eq_cols)), shape=(r, n_var)).tocsr()
A_ub = coo_matrix((vals, (rows, cols)), shape=(r2, n_var)).tocsr()

bounds = [(0, edges[e]["capacity"]) for e in range(E)] + [(0, 1)] * E

res_lp = linprog(c, A_ub=A_ub, b_ub=np.array(b_ub),
                 A_eq=A_eq, b_eq=np.array(b_eq),
                 bounds=bounds, method="highs")

print("=== LP-релаксация ===")
print(f"status = {res_lp.status} ({res_lp.message})")
print(f"LP obj = {res_lp.fun:.2f} у.е.")
y_lp = res_lp.x[E:]
print("y_e (LP):", np.round(y_lp, 3))
print(f"Дробных y_e: {int(((y_lp > 1e-6) & (y_lp < 1-1e-6)).sum())}")

# Загружаем MILP результат
sol = pd.read_csv("solution.csv")
obj_milp = sol["затраты"].sum()
gap = (obj_milp - res_lp.fun) / obj_milp * 100
print(f"\nMILP obj = {obj_milp:.2f}")
print(f"Интегральный зазор = {gap:.2f}%")

with open("lp_vs_milp.txt", "w", encoding="utf-8") as f:
    f.write(f"LP obj: {res_lp.fun:.4f}\n")
    f.write(f"MILP obj: {obj_milp:.4f}\n")
    f.write(f"Gap: {gap:.4f}%\n")
    f.write(f"LP y: {np.round(y_lp, 3).tolist()}\n")