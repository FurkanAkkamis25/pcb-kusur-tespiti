"""Eşik ve tolerans ayarı. Yalnızca geliştirme kartları kullanılır."""
import itertools
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from evaluate import DetectParams, DEV_BOARDS, load_samples, run_all, score

dev = load_samples(boards=DEV_BOARDS)[::4]
rows = []
for tol, thr, area in itertools.product([2, 3], [16, 20, 24], [40, 60]):
    params = DetectParams(tolerance=tol, min_threshold=thr, min_area=area)
    plain, rot = score(run_all(dev, params=params)), score(run_all(dev, params=params, rotated=True))
    rows.append({"tolerance": tol, "min_threshold": thr, "min_area": area,
                 "plain": {k: plain[k] for k in ("precision", "recall", "f1", "class_accuracy")},
                 "rotated": {k: rot[k] for k in ("precision", "recall", "f1", "class_accuracy")}})
    print(f"tol={tol} thr={thr} area={area:3d} | düz P={plain['precision']:.3f} R={plain['recall']:.3f} F1={plain['f1']:.3f} "
          f"| döndürülmüş P={rot['precision']:.3f} R={rot['recall']:.3f} F1={rot['f1']:.3f}", flush=True)
json.dump(rows, open(os.path.join(ROOT, "results", "tuning.json"), "w"), indent=2)
