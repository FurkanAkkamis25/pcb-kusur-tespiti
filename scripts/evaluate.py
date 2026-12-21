"""Tüm deneyler. Çıktılar results/ altına yazılır.

Kurallar ve eşikler yalnızca geliştirme kartlarında (01,04,05,06,07) ayarlandı;
test kartları (08,09,10,11,12) son ölçüme kadar kullanılmadı.
"""
import json
import os
import pickle
import sys
import time
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2
import numpy as np
from joblib import Parallel, delayed

from pcb.classify import FEATURE_NAMES, features_to_vector
from pcb.dataset import CLASSES, DEV_BOARDS, TEST_BOARDS, load_samples
from pcb.detect import DetectParams
from pcb.metrics import iou, match_boxes, prf
from pcb.pipeline import BOX_PADDING, inspect, load_board, padded

RESULTS = os.path.join(ROOT, "results")
cv2.setNumThreads(1)
_boards = {}


def board_of(sample):
    if sample.board not in _boards:
        _boards[sample.board] = load_board(sample.reference_path)
    return _boards[sample.board]


def perturb(image, kind):
    rng = np.random.default_rng(0)
    if kind == "none":
        return image
    if kind.startswith("noise"):
        sigma = float(kind[5:])
        return np.clip(image + rng.normal(0, sigma, image.shape), 0, 255).astype(np.uint8)
    if kind.startswith("bright"):
        return np.clip(image.astype(np.float32) * float(kind[6:]), 0, 255).astype(np.uint8)
    if kind.startswith("blur"):
        k = int(kind[4:])
        return cv2.GaussianBlur(image, (k, k), 0)
    if kind.startswith("jpeg"):
        _, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(kind[4:])])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    raise ValueError(kind)


def run_one(sample, params, rotated=False, kind="none", do_align=True, normalize=True):
    board = board_of(sample)
    image = cv2.imread(sample.rotated_path if rotated else sample.image_path)
    image = perturb(image, kind)
    t = time.perf_counter()
    res = inspect(image, board, params, do_align=do_align, normalize=normalize)
    elapsed = time.perf_counter() - t
    return {
        "name": sample.name, "board": sample.board, "seconds": elapsed, "inliers": res.inliers,
        "boxes": [r.box for r in res.regions], "labels": [r.label for r in res.regions],
        "features": [r.features for r in res.regions], "gt": sample.boxes,
    }


def center_matches(boxes, gts):
    """Tespitin merkezi etiket kutusunun içindeyse doğru kabul edilir (bire bir)."""
    cand = []
    for i, b in enumerate(boxes):
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        for j, g in enumerate(gts):
            if g[0] <= cx <= g[2] and g[1] <= cy <= g[3]:
                cand.append((((cx - (g[0] + g[2]) / 2) ** 2 + (cy - (g[1] + g[3]) / 2) ** 2), i, j))
    used_i, used_j, out = set(), set(), []
    for _, i, j in sorted(cand):
        if i not in used_i and j not in used_j:
            used_i.add(i); used_j.add(j); out.append((i, j))
    return out


def score(records, pad=BOX_PADDING, labels=None):
    tp = fp = fn = tp_iou = fp_iou = fn_iou = cls_tp = 0
    conf = np.zeros((6, 6), int)
    per = defaultdict(lambda: [0, 0, 0])  # sınıf farkında uçtan uca TP/FP/FN
    ious = []
    for k, rec in enumerate(records):
        gts = [g[:4] for g in rec["gt"]]
        boxes = rec["boxes"]
        lab = rec["labels"] if labels is None else labels[k]
        m = center_matches(boxes, gts)
        tp += len(m); fp += len(boxes) - len(m); fn += len(gts) - len(m)
        m_i = match_boxes([padded(b, pad) for b in boxes], gts, 0.5)
        tp_iou += len(m_i); fp_iou += len(boxes) - len(m_i); fn_iou += len(gts) - len(m_i)
        matched = set()
        for i, j in m:
            g = rec["gt"][j][4]
            ious.append(iou(padded(boxes[i], pad), gts[j]))
            conf[CLASSES.index(g), CLASSES.index(lab[i])] += 1
            matched.add(i)
            if lab[i] == g:
                per[g][0] += 1
            else:
                per[g][2] += 1; per[lab[i]][1] += 1
        for i, _ in enumerate(boxes):
            if i not in matched:
                per[lab[i]][1] += 1
        hit = {j for _, j in m}
        for j, g in enumerate(rec["gt"]):
            if j not in hit:
                per[g[4]][2] += 1
    total = sum(v[0] for v in per.values()), sum(v[1] for v in per.values()), sum(v[2] for v in per.values())
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": prf(tp, fp, fn)[0], "recall": prf(tp, fp, fn)[1], "f1": prf(tp, fp, fn)[2],
        "iou50": dict(zip(("precision", "recall", "f1"), prf(tp_iou, fp_iou, fn_iou))),
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "class_accuracy": float(np.trace(conf) / conf.sum()) if conf.sum() else 0.0,
        "end_to_end": dict(zip(("precision", "recall", "f1"), prf(*total))),
        "per_class": {c: dict(zip(("precision", "recall", "f1"), prf(*per[c]))) for c in CLASSES},
        "confusion": conf.tolist(),
    }


def run_all(samples, jobs=8, **kw):
    return Parallel(n_jobs=jobs)(delayed(run_one)(s, **kw) for s in samples)


def main():
    os.makedirs(RESULTS, exist_ok=True)
    dev = load_samples(boards=DEV_BOARDS)
    test = load_samples(boards=TEST_BOARDS)
    out = {"counts": {"dev_images": len(dev), "test_images": len(test),
                      "dev_defects": sum(len(s.boxes) for s in dev), "test_defects": sum(len(s.boxes) for s in test)}}

    # 1) Yöntem karşılaştırmaları: yalnızca geliştirme kartları, hizalamasız (görüntüler zaten hizalı).
    variants = {
        "Önerilen (Gaussian, Otsu, kanal maks.)": {},
        "Medyan filtre": {"filter": "median"},
        "Filtresiz": {"blur": 1},
        "Sabit eşik = 16": {"method": "fixed", "threshold": 16},
        "Sabit eşik = 40": {"method": "fixed", "threshold": 40},
        "Adaptif eşik": {"method": "adaptive"},
        "Gri tonlama farkı": {"channels": "gray"},
        "Morfolojisiz": {"open_size": 1, "close_size": 1, "merge_gap": 0},
        "Toleranssız düz fark": {"tolerance": 0},
    }
    table = {}
    for name, kw in variants.items():
        t = time.time()
        recs = run_all(dev, params=DetectParams(**kw), do_align=False)
        table[name] = score(recs)
        print(f"{name:42s} P={table[name]['precision']:.3f} R={table[name]['recall']:.3f} F1={table[name]['f1']:.3f} "
              f"sınıf={table[name]['class_accuracy']:.3f} ({time.time() - t:.0f}s)", flush=True)
    out["variants_dev"] = table

    # 2) Kutu genişletme miktarı: etiket kutuları geniş çizildiği için dev kartlarında seçilir.
    recs = run_all(dev, params=DetectParams(), do_align=False)
    out["padding_dev"] = {p: score(recs, pad=p)["iou50"]["f1"] for p in range(0, 41, 5)}
    print("padding", out["padding_dev"], flush=True)

    # 3) Geliştirme ve test sonuçları (tam hat: hizalama dahil).
    dev_full = run_all(dev, params=DetectParams())
    test_full = run_all(test, params=DetectParams())
    out["dev"] = score(dev_full)
    out["test"] = score(test_full)
    out["seconds_per_image"] = float(np.mean([r["seconds"] for r in test_full]))
    print("DEV ", {k: out["dev"][k] for k in ("precision", "recall", "f1", "class_accuracy")}, flush=True)
    print("TEST", {k: out["test"][k] for k in ("precision", "recall", "f1", "class_accuracy")}, flush=True)
    print("TEST uçtan uca", out["test"]["end_to_end"], "IoU50", out["test"]["iou50"], flush=True)
    pickle.dump({"dev": dev_full, "test": test_full}, open(os.path.join(RESULTS, "records.pkl"), "wb"))

    # 4) Döndürülmüş görüntüler: etiketler referans koordinatında geçerli olduğu için hizalama da sınanır.
    rot = run_all(test, params=DetectParams(), rotated=True)
    out["rotated_test"] = score(rot)
    print("ROT ", {k: out["rotated_test"][k] for k in ("precision", "recall", "f1", "class_accuracy")}, flush=True)

    # 5) Dayanıklılık: test kartlarının üçte biri, bozulma test görüntüsüne uygulanır.
    subset = test[::3]
    robust = {}
    for kind in ["none", "noise5", "noise10", "noise20", "bright0.7", "bright1.3", "blur5", "blur9", "jpeg50", "jpeg20"]:
        robust[kind] = score(run_all(subset, params=DetectParams(), kind=kind))
        print(f"{kind:10s} F1={robust[kind]['f1']:.3f} P={robust[kind]['precision']:.3f} R={robust[kind]['recall']:.3f} "
              f"sınıf={robust[kind]['class_accuracy']:.3f}", flush=True)
    robust["bright0.7_normalizesiz"] = score(run_all(subset, params=DetectParams(), kind="bright0.7", normalize=False))
    out["robustness"] = robust
    print("bright0.7 normalizesiz F1", robust["bright0.7_normalizesiz"]["f1"], flush=True)

    with open(os.path.join(RESULTS, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
