"""Yöntem karşılaştırması: geliştirme kartlarının yarısı, tam hat, 04_spurious_copper_11 çekimi hariç."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from evaluate import DetectParams, DEV_BOARDS, load_samples, run_all, score
dev = [s for s in load_samples(boards=DEV_BOARDS) if s.name != "04_spurious_copper_11"][::2]
variants = {
    "Önerilen (Gaussian, Otsu, tolerans 3)": {},
    "Medyan filtre": {"filter": "median"},
    "Filtresiz": {"blur": 1},
    "Sabit eşik = 16": {"method": "fixed", "threshold": 16},
    "Sabit eşik = 40": {"method": "fixed", "threshold": 40},
    "Adaptif eşik": {"method": "adaptive"},
    "Gri tonlama farkı": {"channels": "gray"},
    "Morfolojisiz": {"open_size": 1, "close_size": 1, "merge_gap": 0},
    "Toleranssız düz fark": {"tolerance": 0},
}
out = {}
for name, kw in variants.items():
    s = score(run_all(dev, params=DetectParams(**kw)))
    out[name] = {k: s[k] for k in ("precision", "recall", "f1", "class_accuracy")}
    print(f"{name:40s} P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.3f} sınıf={s['class_accuracy']:.3f}", flush=True)
json.dump(out, open(os.path.join(ROOT, "results", "variants_clean.json"), "w"), ensure_ascii=False, indent=2)
