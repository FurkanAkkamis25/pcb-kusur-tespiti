"""Kusur türü sınıflandırma: bakırın topolojisine dayalı öznitelikler ve kurallar.

Temel fikir: kusurun türü şeklinden çok, bakır yollarla kurduğu ilişkiden anlaşılır.
    Eksik bakır -> ped üzerindeyse eksik delik, yolu ikiye bölüyorsa kopuk yol, değilse kenar oyuğu
    Fazla bakır -> iki ayrı yola değiyorsa kısa devre, tek yola değiyorsa çapak, hiçbirine değmiyorsa fazla bakır
"""
import cv2
import numpy as np
from skimage.filters import threshold_multiotsu

FEATURE_NAMES = [
    "area", "perimeter", "circularity", "aspect", "extent", "solidity",
    "signed_diff", "abs_diff", "pad_frac", "copper_frac",
    "touch_components", "split_components", "touch_ratio", "dist_copper",
]


class BoardModel:
    """Referans karttan çıkarılan, her görüntü için yeniden hesaplanmayan bilgiler."""

    def __init__(self, reference):
        self.reference = reference
        blurred = cv2.GaussianBlur(reference, (5, 5), 0)
        self.green = blurred[:, :, 1]
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        # Gümüş pedler düşük doygunluklu ve parlaktır, kartın geri kalanı doygun yeşildir.
        self.pad = ((hsv[:, :, 1] < 90) & (hsv[:, :, 2] > 110)).astype(np.uint8)
        sample = self.green[self.pad == 0]
        sample = sample[:: max(1, sample.size // 200000)]
        self.copper_threshold = float(threshold_multiotsu(sample, classes=2)[0])
        self.copper = ((self.green > self.copper_threshold) | (self.pad > 0)).astype(np.uint8)


def _shape_features(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.countNonZero(mask))
    perimeter = cv2.arcLength(contour, True)
    hull = cv2.contourArea(cv2.convexHull(contour))
    (_, _), (w, h), _ = cv2.minAreaRect(contour)
    return {
        "area": area,
        "perimeter": perimeter,
        "circularity": 4 * np.pi * area / (perimeter ** 2 + 1e-6),
        "aspect": max(w, h) / (min(w, h) + 1e-6),
        "extent": area / (mask.shape[0] * mask.shape[1]),
        "solidity": area / (hull + 1e-6),
    }


def _significant(labels, n, min_size):
    return {i for i in range(1, n) if np.count_nonzero(labels == i) >= min_size}


def region_features(region, aligned, board, margin=45, touch_px=2, min_part=40):
    x0, y0, x1, y1 = region.box
    h, w = board.reference.shape[:2]
    wx0, wy0, wx1, wy1 = max(x0 - margin, 0), max(y0 - margin, 0), min(x1 + margin, w), min(y1 + margin, h)

    defect = np.zeros((wy1 - wy0, wx1 - wx0), np.uint8)
    defect[y0 - wy0:y1 - wy0, x0 - wx0:x1 - wx0] = region.mask > 0
    inside = defect > 0

    test_green = cv2.GaussianBlur(aligned, (5, 5), 0)[wy0:wy1, wx0:wx1, 1].astype(np.float32)
    ref_green = board.green[wy0:wy1, wx0:wx1].astype(np.float32)
    signed = float((test_green - ref_green)[inside].mean())

    pad = board.pad[wy0:wy1, wx0:wx1]
    copper = board.copper[wy0:wy1, wx0:wx1]

    # Bağlantı analizi doğrudan test görüntüsünün bakır maskesi üzerinde yapılır:
    # kusurun gerçekten bir şeye değip değmediğini kart görüntüsünün kendisi söyler.
    test_sharp = cv2.GaussianBlur(aligned, (3, 3), 0)[wy0:wy1, wx0:wx1, 1]
    test_copper = ((test_sharp > board.copper_threshold) | (pad > 0)).astype(np.uint8)
    ring = cv2.dilate(defect, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * touch_px + 1, 2 * touch_px + 1))) > 0

    # Fazla bakır: kusuru içeren test bileşeni, referansta ayrı olan kaç yolu birleştiriyor?
    ref_outside = ((copper > 0) & ~ring).astype(np.uint8)
    n_ref, labels_ref = cv2.connectedComponents(ref_outside, connectivity=4)
    big_ref = _significant(labels_ref, n_ref, min_part)
    n_test, labels_test = cv2.connectedComponents(test_copper, connectivity=4)
    ids = labels_test[inside & (test_copper > 0)]
    touching = set()
    if ids.size:
        owner = int(np.bincount(ids).argmax())
        if owner:
            touching = {int(i) for i in np.unique(labels_ref[labels_test == owner]) if int(i) in big_ref}

    # Eksik bakır: kusura komşu referans yolu, testte kaç parçaya bölünmüş?
    n_whole, labels_whole = cv2.connectedComponents(copper.astype(np.uint8), connectivity=8)
    hosts = np.bincount(labels_whole[inside])
    host_id = int(hosts[1:].argmax()) + 1 if hosts.size > 1 else 0
    split = 0
    if host_id:
        remaining = ((labels_whole == host_id) & (test_copper > 0)).astype(np.uint8)
        n_cut, labels_cut = cv2.connectedComponents(remaining, connectivity=8)
        split = len(_significant(labels_cut, n_cut, min_part))

    grown = ring.astype(np.uint8)
    dist = cv2.distanceTransform((copper == 0).astype(np.uint8), cv2.DIST_L2, 3)

    f = _shape_features(region.mask)
    f.update({
        "signed_diff": signed,
        "abs_diff": float(np.abs(test_green - ref_green)[inside].mean()),
        "pad_frac": float(pad[inside].mean()),
        "copper_frac": float(copper[inside].mean()),
        "touch_components": float(len(touching)),
        "split_components": float(split),
        "touch_ratio": float(np.mean(copper[(grown > 0) & ~inside] > 0)) if np.any((grown > 0) & ~inside) else 0.0,
        "dist_copper": float(dist[inside].max()),
    })
    return f


def rule_classify(f):
    if f["pad_frac"] > 0.25:
        return "missing_hole"
    if f["copper_frac"] > 0.5:  # bakır vardı, kaybolmuş
        return "open_circuit" if f["split_components"] >= 2 else "mouse_bite"
    if f["touch_components"] >= 2:
        return "short"
    if f["touch_components"] == 1:
        return "spur"
    return "spurious_copper"


def features_to_vector(f):
    return np.array([f[name] for name in FEATURE_NAMES], dtype=np.float64)
