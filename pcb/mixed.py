"""Gösterim için karma örnek: aynı kartın farklı görüntülerindeki kusurları tek görüntüde birleştirir.

Veri setindeki her görüntüde yalnızca tek türde kusur vardır. Aynı kart modelinin
görüntüleri aynı referansı paylaştığı için, her türden bir görüntü referansa hizalanır
ve etiketli kusur bölgeleri referansın üzerine kopyalanır. Sonuç, altı türün hepsini
içeren yapay bir test kartıdır; yalnızca arayüzde gösterim içindir, ölçümlerde kullanılmaz.
"""
import cv2
import numpy as np

from .align import align
from .detect import match_brightness

PAD = 6


def _overlaps(box, taken, gap=20):
    x0, y0, x1, y1 = box
    return any(x0 < b[2] + gap and b[0] < x1 + gap and y0 < b[3] + gap and b[1] < y1 + gap for b in taken)


def make_mixed(samples, reference, per_class=2):
    """samples: aynı karta ait, her sınıftan en az bir örnek. Döner: (görüntü, [(x0, y0, x1, y1, sınıf)])."""
    out = reference.copy()
    h, w = reference.shape[:2]
    placed = []
    by_class = {}
    for s in samples:
        by_class.setdefault(s.defect_class, s)
    for cls, s in by_class.items():
        test = cv2.imread(s.image_path)
        al = align(test, reference)
        aligned = match_brightness(al.image, reference, al.valid)
        count = 0
        for x0, y0, x1, y1, label in s.boxes:
            corners = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
            pts = cv2.perspectiveTransform(corners, al.homography).reshape(-1, 2)
            bx0, by0 = np.floor(pts.min(0)).astype(int) - PAD
            bx1, by1 = np.ceil(pts.max(0)).astype(int) + PAD
            bx0, by0, bx1, by1 = max(bx0, 30), max(by0, 30), min(bx1, w - 30), min(by1, h - 30)
            if bx1 <= bx0 or by1 <= by0 or _overlaps((bx0, by0, bx1, by1), placed):
                continue
            if (al.valid[by0:by1, bx0:bx1] == 0).any():
                continue
            out[by0:by1, bx0:bx1] = aligned[by0:by1, bx0:bx1]
            placed.append((bx0, by0, bx1, by1, label))
            count += 1
            if count >= per_class:
                break
    return out, placed
