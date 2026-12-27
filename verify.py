"""
Независимая проверка (NumPy, без солвера):
- y_e in {0,1};
- x_e >= 0;
- x_e <= cap_e * y_e (включая связку big-M);
- баланс потока в каждой вершине;
- поток из s = D;
- пересчёт целевой функции.
"""
import json
import numpy as np
import pandas as pd

with open("data_variant15.json", encoding="utf-8") as f:
    d = json.load(f)
nodes = d["nodes"]; edges = d["edges"]
S = d["meta"]["source"]; T = d["meta"]["sink"]
D = d["meta"]["demand"]
N = len(nodes); E = len(edges)

sol = pd.read_csv("solution.csv")
x = sol["x (поток)"].values
y = sol["y (открыт)"].values
tol = 1e-7

checks = []
checks.append(("y in {0,1}", np.all((y >= -tol) & (y <= 1+tol)) and
               np.all(np.abs(y - np.round(y)) < tol), float(y.min())))
checks.append(("x >= 0", np.all(x >= -tol), float(x.min())))
checks.append(("x <= cap*y", np.all(x <= np.array([e["capacity"] for e in edges])*np.round(y) + tol),
               float((x - np.array([e["capacity"] for e in edges])*np.round(y)).max())))

# Баланс
for v in nodes:
    if v in (S, T): continue
    inflow = sum(x[e] for e in range(E) if edges[e]["v"] == v)
    outflow = sum(x[e] for e in range(E) if edges[e]["u"] == v)
    checks.append((f"balance_v{v}", abs(inflow - outflow) <= tol, inflow - outflow))

inflow_t = sum(x[e] for e in range(E) if edges[e]["v"] == T)
outflow_t = sum(x[e] for e in range(E) if edges[e]["u"] == T)
checks.append((f"flow_at_t={D}", abs(inflow_t - outflow_t - D) <= tol, inflow_t - outflow_t))

# Цель
obj = sum(edges[e]["fixed_cost"]*np.round(y[e]) + edges[e]["variable_cost"]*x[e]
          for e in range(E))

ok = True
with open("verification.txt", "w", encoding="utf-8") as f:
    f.write("=== Независимая проверка (NumPy) ===\n")
    for name, passed, val in checks:
        f.write(f"{'OK ' if passed else 'FAIL'} {name:20s} val={val:.4f}\n")
        ok &= passed
    f.write(f"\nALL PASS: {ok}\n")
    f.write(f"objective (recheck) = {obj:.4f}\n")

print("=== Независимая проверка ===")
print(f"все ограничения выполнены: {ok}")
print(f"objective (пересчёт) = {obj:.4f}")