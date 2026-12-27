import json
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

with open("data_variant15.json", encoding="utf-8") as f:
    d = json.load(f)
edges = d["edges"]; S = d["meta"]["source"]; T = d["meta"]["sink"]

sol = pd.read_csv("solution.csv")
x_map = dict(zip(sol["id"], sol["x (поток)"]))
y_map = dict(zip(sol["id"], sol["y (открыт)"]))

G = nx.DiGraph()
for e in edges:
    G.add_edge(e["u"], e["v"], id=e["id"],
               open_=y_map.get(e["id"], 0) > 0.5,
               flow=x_map.get(e["id"], 0.0),
               cap=e["capacity"])

pos = nx.spring_layout(G, seed=10202, k=1.2)
plt.figure(figsize=(12, 8))
node_colors = ["red" if n == S else "green" if n == T else "skyblue"
               for n in G.nodes()]
nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=600)
nx.draw_networkx_labels(G, pos, font_size=10, font_weight="bold")
for u, v, data in G.edges(data=True):
    if data["open_"]:
        nx.draw_networkx_edges(G, pos, [(u, v)], edge_color="green",
                               width=2, arrows=True,
                               connectionstyle="arc3,rad=0.1")
    else:
        nx.draw_networkx_edges(G, pos, [(u, v)], edge_color="lightgray",
                               style="dotted", width=1, arrows=True,
                               connectionstyle="arc3,rad=0.1")
    if data["flow"] > 0:
        midx = (pos[u][0] + pos[v][0]) / 2
        midy = (pos[u][1] + pos[v][1]) / 2
        plt.text(midx, midy, f"{data['flow']:.0f}/{data['cap']:.0f}",
                 fontsize=8,
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
plt.title("Fixed-charge network design: открытые каналы и потоки")
plt.axis("off")
plt.tight_layout()
plt.savefig("network.png", dpi=150)
print("network.png сохранён")