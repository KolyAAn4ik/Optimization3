"""
MILP-модель fixed-charge network design.
Переменные:
  x_e >= 0   — поток по каналу e (Мбит/с)
  y_e in {0,1} — открыт ли канал e
Цель: min sum_e (F_e * y_e + c_e * x_e)
Ограничения:
  баланс потока в вершинах (кроме s, t);
  F = D (спрос);
  0 <= x_e <= cap_e * y_e   (big-M: cap_e — естественная M);
  y_e in {0,1}, x_e >= 0.
"""
import json
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds

with open("data_variant15.json", encoding="utf-8") as f:
    d = json.load(f)

nodes = d["nodes"]; edges = d["edges"]
S = d["meta"]["source"]; T = d["meta"]["sink"]
D = d["meta"]["demand"]
N = len(nodes); E = len(edges)

# Индексация переменных: x_0..x_{E-1}, y_0..y_{E-1}
# всего 2E переменных
n_x = E; n_y = E
n_var = 2 * E

def ix(e): return e
def iy(e): return E + e

# Цель
c = np.zeros(n_var)
for e in range(E):
    c[ix(e)] = edges[e]["variable_cost"]
    c[iy(e)] = edges[e]["fixed_cost"]

# Ограничения
rows, cols, vals, lb, ub = [], [], [], [], []
r = 0

# 1) Баланс для каждой вершины, кроме s, t:
#    in - out = 0
for v in nodes:
    if v in (S, T):
        continue
    for e in range(E):
        if edges[e]["v"] == v:
            rows.append(r); cols.append(ix(e)); vals.append(1.0)
        if edges[e]["u"] == v:
            rows.append(r); cols.append(ix(e)); vals.append(-1.0)
    lb.append(0.0); ub.append(0.0)
    r += 1

# 2) Источник: out - in = D
for e in range(E):
    if edges[e]["u"] == S:
        rows.append(r); cols.append(ix(e)); vals.append(1.0)
    if edges[e]["v"] == S:
        rows.append(r); cols.append(ix(e)); vals.append(-1.0)
lb.append(D); ub.append(D)
r += 1

# 3) Сток: in - out = D
for e in range(E):
    if edges[e]["v"] == T:
        rows.append(r); cols.append(ix(e)); vals.append(1.0)
    if edges[e]["u"] == T:
        rows.append(r); cols.append(ix(e)); vals.append(-1.0)
lb.append(D); ub.append(D)
r += 1

# 4) x_e - cap_e * y_e <= 0  (big-M = cap_e)
for e in range(E):
    rows.append(r); cols.append(ix(e)); vals.append(1.0)
    rows.append(r); cols.append(iy(e)); vals.append(-edges[e]["capacity"])
    lb.append(-np.inf); ub.append(0.0)
    r += 1

# Матрица
from scipy.sparse import coo_matrix
A = coo_matrix((vals, (rows, cols)), shape=(r, n_var)).tocsr()

# Интегральность: x — непрерывные, y — бинарные
integrality = np.array([0]*n_x + [1]*n_y)

bounds_lower = np.zeros(n_var)
bounds_upper = np.concatenate([
    [e["capacity"] for e in edges],   # x_e <= cap_e (дублируется big-M, но полезно)
    [1.0] * n_y                        # y_e <= 1
])

res = milp(c=c, constraints=LinearConstraint(A, lb, ub),
           integrality=integrality,
           bounds=Bounds(bounds_lower, bounds_upper),
           options={"disp": False, "mip_rel_gap": 0.0, "time_limit": 60})

print("=== MILP статус ===")
print(f"status = {res.status} ({res.message})")
if res.x is not None:
    x = res.x[:E]; y = res.x[E:]
    obj = res.fun
    print(f"Целевая функция: {obj:.2f} у.е.")
    print(f"MIP gap: {res.mip_gap if hasattr(res, 'mip_gap') else '—'}")
    print(f"Открыто каналов: {int(round(y.sum()))} из {E}")
    print("\n=== Потоки и открытые каналы ===")
    rows_out = []
    for e in range(E):
        rows_out.append({
            "id": edges[e]["id"], "u→v": f"{edges[e]['u']}→{edges[e]['v']}",
            "y (открыт)": round(y[e]), "x (поток)": round(x[e], 2),
            "cap": edges[e]["capacity"],
            "fixed": edges[e]["fixed_cost"], "var": edges[e]["variable_cost"],
            "затраты": round(edges[e]["fixed_cost"]*round(y[e]) + edges[e]["variable_cost"]*x[e], 2)
        })
    df = pd.DataFrame(rows_out)
    print(df.to_string(index=False))
    df.to_csv("solution.csv", index=False)

    # Лог
    with open("solver.log", "w", encoding="utf-8") as f:
        f.write(f"Status: {res.status} ({res.message})\n")
        f.write(f"Objective: {obj:.2f}\n")
        f.write(f"y_e: {y.round().astype(int).tolist()}\n")
        f.write(f"x_e: {x.round(2).tolist()}\n")