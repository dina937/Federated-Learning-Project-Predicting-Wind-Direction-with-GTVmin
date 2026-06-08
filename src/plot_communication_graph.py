"""
FL network graphs for 28 FMI weather stations.

Draws three panels on a Finland map:
  - System A: k-NN graph (k=3)
  - System B: k-NN graph (k=5)
  - System C: fully connected

Stations are nodes; edges use inverse-Haversine-distance neighbours.
Nodes are coloured by region and numbered (see KEY printed at the end).

Requirements:  pip install matplotlib numpy
The Finland outline is optional: if 'finland.geojson' is present (or can be
downloaded) it is drawn; otherwise the script still runs without the outline.
"""

import json
import math
import os
import urllib.request

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------------
# 1. Station data: (FMISID, name, latitude, longitude)
# ---------------------------------------------------------------------------
STATIONS = [
    (100909, "Lemland Nyhamn", 59.96, 19.95),
    (151048, "Lumparland Långnäs harbour", 60.12, 20.30),
    (100917, "Jomala Jomalaby", 60.18, 19.99),
    (100928, "Kumlinge", 60.26, 20.75),
    (100996, "Helsinki Harmaja", 60.11, 24.98),
    (100971, "Helsinki Kaisaniemi", 60.18, 24.94),
    (874863, "Espoo Tapiola", 60.18, 24.79),
    (101004, "Helsinki Kumpula", 60.20, 24.96),
    (101009, "Helsinki Malmi airfield", 60.25, 25.05),
    (101237, "Lappeenranta airport", 61.04, 28.15),
    (101246, "Lappeenranta Konnunsuo", 61.04, 28.56),
    (101252, "Lappeenranta Hiekkapakka", 61.20, 28.47),
    (101254, "Parikkala Koitsanlahti", 61.44, 29.46),
    (101441, "Savonlinna Punkaharju Laukansaari", 61.80, 29.32),
    (101462, "Vaasa airport", 63.06, 21.75),
    (101485, "Vaasa Klemettilä", 63.10, 21.64),
    (101609, "Juuka Niemelä", 63.23, 29.23),
    (101636, "Lieksa Lampela", 63.32, 30.05),
    (101690, "Ylivieska airfield", 64.05, 24.72),
    (101695, "Haapavesi Mustikkamäki", 64.14, 25.42),
    (101787, "Siikajoki Ruukki", 64.68, 25.09),
    (101786, "Oulu airport", 64.93, 25.37),
    (101776, "Hailuoto Keskikylä", 65.02, 24.73),
    (101987, "Kittilä Kenttärova", 67.99, 24.24),
    (101985, "Kittilä Matorova", 68.00, 24.24),
    (778135, "Kittilä Lompolonvuoma", 68.00, 24.21),
    (102017, "Enontekiö Kilpisjärvi Saana", 69.04, 20.85),
    (102016, "Enontekiö Kilpisjärvi", 69.05, 20.79),
]

# Sort south -> north so the numbering reads naturally
STATIONS.sort(key=lambda s: s[2])
names = [s[1] for s in STATIONS]
lat = np.array([s[2] for s in STATIONS])
lon = np.array([s[3] for s in STATIONS])
N = len(STATIONS)

# ---------------------------------------------------------------------------
# 2. Regions (latitude bands) and colours
# ---------------------------------------------------------------------------
def region(la):
    if la < 62:
        return "South"
    if la < 64.5:
        return "Central"
    return "North"

COLORS = {"South": "#d62728", "Central": "#2ca02c", "North": "#1f77b4"}
regions = [region(la) for la in lat]

# ---------------------------------------------------------------------------
# 3. Haversine distance matrix (great-circle, km)
# ---------------------------------------------------------------------------
def haversine(i, j):
    la1, lo1 = math.radians(lat[i]), math.radians(lon[i])
    la2, lo2 = math.radians(lat[j]), math.radians(lon[j])
    a = (math.sin((la2 - la1) / 2) ** 2
         + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2)
    return 2 * 6371.0 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

D = np.array([[haversine(i, j) if i != j else 0.0
               for j in range(N)] for i in range(N)])

# ---------------------------------------------------------------------------
# 4. Build edge sets
# ---------------------------------------------------------------------------
def knn_edges(k):
    """Undirected k-nearest-neighbour edges (symmetrised)."""
    edges = set()
    for i in range(N):
        for j in np.argsort(D[i])[1:k + 1]:        # skip self at index 0
            edges.add(tuple(sorted((i, int(j)))))
    return edges

E_k3 = knn_edges(3)
E_k5 = knn_edges(5)
E_fc = {(i, j) for i in range(N) for j in range(i + 1, N)}

# ---------------------------------------------------------------------------
# 5. Spread same-town clusters apart (DISPLAY ONLY) so numbers stay legible.
#    Distances/edges are always computed on the TRUE coordinates above.
# ---------------------------------------------------------------------------
dlon, dlat = lon.copy(), lat.copy()
used = [False] * N
for i in range(N):
    if used[i]:
        continue
    group = [j for j in range(N)
             if abs(lon[j] - lon[i]) < 0.35 and abs(lat[j] - lat[i]) < 0.35]
    if len(group) > 1:
        cx, cy = lon[group].mean(), lat[group].mean()
        for k, j in enumerate(group):
            ang = 2 * math.pi * k / len(group)
            dlon[j] = cx + 0.42 * math.cos(ang)
            dlat[j] = cy + 0.42 * math.sin(ang)
            used[j] = True
    used[i] = True

# ---------------------------------------------------------------------------
# 6. Finland outline (optional)
# ---------------------------------------------------------------------------
def load_finland_outline():
    path = "finland.geojson"
    url = ("https://raw.githubusercontent.com/johan/world.geo.json/"
           "master/countries/FIN.geo.json")
    try:
        if not os.path.exists(path):
            urllib.request.urlretrieve(url, path)
        geom = json.load(open(path))["features"][0]["geometry"]["coordinates"]
        return geom
    except Exception as exc:                       # noqa: BLE001
        print(f"(Finland outline unavailable, skipping: {exc})")
        return None

OUTLINE = load_finland_outline()

def draw_outline(ax):
    if not OUTLINE:
        return
    for ring in OUTLINE:
        a = np.array(ring)
        ax.plot(a[:, 0], a[:, 1], color="#444", lw=0.9, zorder=1)

# ---------------------------------------------------------------------------
# 7. Plot
# ---------------------------------------------------------------------------
ASPECT = 1 / math.cos(math.radians(63))            # correct lon/lat proportions
panels = [
    ("System A: k-NN graph (k=3)", E_k3, 0.55),
    ("System A: k-NN graph (k=5)", E_k5, 0.45),
    ("System B: fully connected", E_fc, 0.12),
]
legend_handles = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS[r],
           markersize=10, label=f"{r} Finland")
    for r in COLORS
]

fig, axes = plt.subplots(1, 3, figsize=(21, 9.5))
for ax, (title, edges, edge_alpha) in zip(axes, panels):
    draw_outline(ax)
    for i, j in edges:
        ax.plot([dlon[i], dlon[j]], [dlat[i], dlat[j]],
                color="#888", lw=0.6, alpha=edge_alpha, zorder=2)
    for r in COLORS:
        m = [k for k in range(N) if regions[k] == r]
        ax.scatter(dlon[m], dlat[m], c=COLORS[r], s=120, zorder=3,
                   edgecolors="white", linewidths=1.2)
    for k in range(N):
        ax.annotate(str(k + 1), (dlon[k], dlat[k]), ha="center", va="center",
                    fontsize=7, color="white", fontweight="bold", zorder=4)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_xlim(18.5, 32)
    ax.set_ylim(59, 71)
    ax.set_aspect(ASPECT)
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(handles=legend_handles, loc="lower right",
              fontsize=9, framealpha=0.95)

fig.suptitle("FL network graphs — 28 FMI weather stations",
             fontsize=16, fontweight="bold", y=0.97)
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig("network_28_stations.png", dpi=160, bbox_inches="tight")
print("Saved network_28_stations.png")
print(f"Edges -> k=3: {len(E_k3)}, k=5: {len(E_k5)}, fully connected: {len(E_fc)}")

# ---------------------------------------------------------------------------
# 8. Print the number -> station key
# ---------------------------------------------------------------------------
print("\nKEY (number -> station):")
current = None
for k in range(N):
    if regions[k] != current:
        current = regions[k]
        print(f"  -- {current} Finland --")
    print(f"  {k + 1:2d}. {names[k]}")
