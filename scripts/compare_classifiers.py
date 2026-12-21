"""Kural tabanlı sınıflandırma ile SVM ve Random Forest karşılaştırması.

Tespit edilen ve bir etikete denk gelen bölgelerin öznitelikleri kullanılır.
Aynı kartın görüntüleri eğitim ve teste karışmasın diye bölme kart bazında yapılır.
"""
import json
import os
import pickle
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from evaluate import center_matches
from pcb.classify import FEATURE_NAMES, features_to_vector, rule_classify
from pcb.dataset import CLASSES

RESULTS = os.path.join(ROOT, "results")


def collect(records):
    X, y, groups, rules = [], [], [], []
    for rec in records:
        gts = [g[:4] for g in rec["gt"]]
        for i, j in center_matches(rec["boxes"], gts):
            f = rec["features"][i]
            X.append(features_to_vector(f))
            y.append(CLASSES.index(rec["gt"][j][4]))
            groups.append(rec["board"])
            rules.append(CLASSES.index(rule_classify(f)))
    return np.array(X), np.array(y), np.array(groups), np.array(rules)


def models():
    return {
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", random_state=0)),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1),
    }


def main():
    data = pickle.load(open(os.path.join(RESULTS, "records.pkl"), "rb"))
    Xd, yd, gd, rd = collect(data["dev"])
    Xt, yt, gt, rt = collect(data["test"])
    out = {"holdout": {}, "leave_one_board_out": {}}

    out["holdout"]["Kural tabanlı"] = {"accuracy": accuracy_score(yt, rt), "macro_f1": f1_score(yt, rt, average="macro"),
                                       "confusion": confusion_matrix(yt, rt, labels=range(6)).tolist()}
    for name, m in models().items():
        p = m.fit(Xd, yd).predict(Xt)
        out["holdout"][name] = {"accuracy": accuracy_score(yt, p), "macro_f1": f1_score(yt, p, average="macro"),
                                "confusion": confusion_matrix(yt, p, labels=range(6)).tolist()}

    X, y, g, r = np.vstack([Xd, Xt]), np.r_[yd, yt], np.r_[gd, gt], np.r_[rd, rt]
    logo = LeaveOneGroupOut()
    out["leave_one_board_out"]["Kural tabanlı"] = {b: accuracy_score(y[g == b], r[g == b]) for b in sorted(set(g))}
    for name in models():
        res = {}
        for tr, te in logo.split(X, y, g):
            m = models()[name].fit(X[tr], y[tr])
            res[str(g[te][0])] = accuracy_score(y[te], m.predict(X[te]))
        out["leave_one_board_out"][name] = res

    rf = models()["Random Forest"].fit(Xd, yd)
    out["rf_importance"] = dict(sorted(zip(FEATURE_NAMES, rf.feature_importances_.round(4).tolist()), key=lambda kv: -kv[1]))
    for name, v in out["holdout"].items():
        print(f"{name:16s} test doğruluk={v['accuracy']:.4f} makro-F1={v['macro_f1']:.4f}")
    for name, v in out["leave_one_board_out"].items():
        print(f"{name:16s} kart-dışı ort.={np.mean(list(v.values())):.4f} en düşük={min(v.values()):.4f}")
    print(out["rf_importance"])
    with open(os.path.join(RESULTS, "classifiers.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
