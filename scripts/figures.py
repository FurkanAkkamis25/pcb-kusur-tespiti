"""Rapor grafikleri ve örnek çıktı görselleri."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from pcb.dataset import CLASSES, CLASSES_TR, load_samples
from pcb.pipeline import draw, inspect, load_board

R = os.path.join(ROOT, "results")
INK, MUTED, GRID, BAR, SURFACE = "#1f2328", "#5f6670", "#e4e6e9", "#2a78d6", "#fcfcfb"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.edgecolor": GRID, "font.family": "DejaVu Sans"})
metrics = json.load(open(os.path.join(R, "metrics.json")))


def bars(names, values, title, path, xlabel="F1 skoru", highlight=None):
    fig, ax = plt.subplots(figsize=(8, 0.46 * len(names) + 1.5))
    y = np.arange(len(names))
    ax.barh(y, values, height=0.56, color=[BAR if highlight is None or i == highlight else "#9fb8d3" for i in range(len(names))])
    ax.set_yticks(y, names); ax.invert_yaxis(); ax.set_xlim(0, 1.08); ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=12)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    for i, v in enumerate(values):
        ax.text(v + 0.012, i, f"{v:.3f}", va="center", fontsize=10, color=INK)
    fig.tight_layout(); fig.savefig(path, dpi=160, facecolor=SURFACE); plt.close(fig)


v = json.load(open(os.path.join(R, "variants_clean.json")))
bars(list(v), [x["f1"] for x in v.values()], "Yöntem karşılaştırması (geliştirme kartları)", os.path.join(R, "yontem_karsilastirma.png"), highlight=0)

names = {"none": "Bozulmasız", "noise5": "Gürültü σ=5", "noise10": "Gürültü σ=10", "noise20": "Gürültü σ=20",
         "bright0.7": "Parlaklık ×0,7", "bright1.3": "Parlaklık ×1,3", "blur5": "Bulanıklık 5×5", "blur9": "Bulanıklık 9×9",
         "jpeg50": "JPEG %50", "jpeg20": "JPEG %20", "bright0.7_normalizesiz": "Parlaklık ×0,7, eşitleme yok"}
rb = metrics["robustness"]
bars([names[k] for k in names], [rb[k]["f1"] for k in names], "Bozulmalara dayanıklılık (test kartları)", os.path.join(R, "dayaniklilik.png"))

conf = np.array(metrics["test"]["confusion"])
labels = [CLASSES_TR[c] for c in CLASSES]
cmap = LinearSegmentedColormap.from_list("mavi", ["#f0f5fb", "#2a78d6"])
fig, ax = plt.subplots(figsize=(7, 5.6))
ax.imshow(conf, cmap=cmap, vmin=0)
ax.set_xticks(range(6), labels, rotation=35, ha="right"); ax.set_yticks(range(6), labels)
ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek"); ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
for i in range(6):
    for j in range(6):
        if conf[i, j]:
            ax.text(j, i, conf[i, j], ha="center", va="center", color="white" if conf[i, j] > conf.max() / 2 else INK)
ax.set_title("Kural tabanlı sınıflandırma, test kartları", loc="left", fontweight="bold", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(R, "karisiklik_matrisi.png"), dpi=160, facecolor=SURFACE); plt.close(fig)

# Örnek sonuçlar: her sınıftan bir döndürülmüş test görüntüsü
tiles = []
for cls in CLASSES:
    s = [x for x in load_samples(boards=["09"]) if x.defect_class == cls][0]
    res = inspect(cv2.imread(s.rotated_path), load_board(s.reference_path))
    out = draw(res.aligned, res.regions, thickness=5, font_size=34)
    r = res.regions[0].box
    y0, x0 = max(r[1] - 220, 0), max(r[0] - 300, 0)
    tiles.append(cv2.resize(out[y0:y0 + 440, x0:x0 + 600], (600, 440)))
cv2.imwrite(os.path.join(R, "ornek_sonuclar.png"), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))
