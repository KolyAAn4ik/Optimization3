"""
Генерация данных варианта 15 (seed=10202).
Fixed-charge network design: 10 узлов, 15 каналов-кандидатов.
Источник s=0, сток t=9. Требуемый поток D (спрос).
У каждого канала: fixed_cost (фикс. затраты на строительство),
variable_cost (затраты на единицу потока), capacity.
"""
import json
import numpy as np

SEED = 10202
rng = np.random.default_rng(SEED)

N_NODES = 10
N_CANDIDATES = 15
SOURCE = 0
SINK = 9
DEMAND = 100.0        # требуемый поток (Мбит/с)

possible = [(i, j) for i in range(N_NODES) for j in range(i+1, N_NODES)]

# Гарантируем связность: цепочка 0→1→...→9
chain = [(i, i+1) for i in range(N_NODES-1)]
remaining = [e for e in possible if e not in chain]
rng.shuffle(remaining)
extra = remaining[:N_CANDIDATES - len(chain)]
edges = sorted(chain + extra)

fixed_cost = rng.integers(200, 800, len(edges)).astype(float)
variable_cost = rng.integers(1, 8, len(edges)).astype(float)
capacity = rng.integers(60, 150, len(edges)).astype(float)

data = {
    "meta": {
        "variant": 15, "seed": SEED,
        "N": 2, "Q": 2, "Y": 26,
        "n_nodes": N_NODES,
        "n_edges": len(edges),
        "source": SOURCE, "sink": SINK,
        "demand": DEMAND,
        "units": {
            "flow": "Мбит/с",
            "capacity": "Мбит/с",
            "fixed_cost": "у.е.",
            "variable_cost": "у.е./Мбит/с"
        }
    },
    "nodes": list(range(N_NODES)),
    "edges": [
        {"id": k, "u": int(u), "v": int(v),
         "fixed_cost": float(fixed_cost[k]),
         "variable_cost": float(variable_cost[k]),
         "capacity": float(capacity[k])}
        for k, (u, v) in enumerate(edges)
    ]
}

with open("data_variant15.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

print("=== Данные варианта 15 (seed=10202) ===")
print(f"Узлов: {N_NODES}, каналов-кандидатов: {len(edges)}")
print(f"Источник: {SOURCE}, сток: {SINK}, спрос D={DEMAND}")
print("\nКаналы (u→v, fixed, var, cap):")
for e in data["edges"]:
    print(f"  {e['id']:2d}: {e['u']:2d}→{e['v']:2d}  F={e['fixed_cost']:4.0f}  "
          f"c={e['variable_cost']:3.0f}  cap={e['capacity']:4.0f}")

import networkx as nx
G = nx.DiGraph()
G.add_nodes_from(data["nodes"])
for e in data["edges"]:
    G.add_edge(e["u"], e["v"], capacity=e["capacity"])
print(f"\nСток достижим: {nx.has_path(G, SOURCE, SINK)}")
print(f"Максимальный поток в сети-кандидате: "
      f"{nx.maximum_flow_value(G, SOURCE, SINK)}")
print("Файл data_variant15.json сохранён.")