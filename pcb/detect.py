"""Fark görüntüsünden kusur bölgelerinin çıkarılması."""
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class DetectParams:
    blur: int = 5              # Gaussian çekirdeği
    filter: str = "gaussian"   # gaussian | median
    method: str = "otsu"       # otsu | fixed | adaptive
    threshold: int = 30        # method="fixed" için eşik
    channels: str = "max"      # max: kanalların en büyük farkı, gray: gri tonlama farkı
    min_threshold: int = 16    # Otsu'nun gürültüye inmesini engelleyen alt sınır
    tolerance: int = 3         # hizalama toleransı (piksel): test, referansın bu komşuluğuna göre ölçülür
    border: int = 10           # görüntü kenarında yok sayılan şerit
    close_size: int = 7
    open_size: int = 3
    min_area: int = 40
    max_area: int = 40000
    merge_gap: int = 12        # birbirine bu kadar yakın parçalar tek kusur sayılır


@dataclass
class Region:
    box: tuple                 # (x0, y0, x1, y1)
    mask: np.ndarray           # tam görüntü boyutunda değil, kutu boyutunda maske
    area: int
    label: str = ""
    score: float = 0.0
    features: dict = field(default_factory=dict)


def preprocess(image, blur=5, kind="gaussian"):
    if blur <= 1:
        return image
    if kind == "median":
        return cv2.medianBlur(image, blur)
    return cv2.GaussianBlur(image, (blur, blur), 0)


def match_brightness(image, reference, valid=None):
    """Her kanalın ortalama ve standart sapmasını referansa eşitler.

    Kusurlar görüntünün çok küçük bir bölümü olduğundan istatistikleri bozmaz;
    böylece global ışık ve kontrast değişimleri fark görüntüsüne yansımaz.
    """
    usable = np.ones(image.shape[:2], bool) if valid is None else valid > 0
    out = image.copy()
    for c in range(3):
        # Doymuş pikseller gerçek parlaklığı taşımaz, istatistiğe katılmaz.
        keep = usable & (image[:, :, c] < 250) & (reference[:, :, c] < 250)
        a, r = image[:, :, c][keep].astype(np.float32), reference[:, :, c][keep].astype(np.float32)
        gain = (r.std() + 1e-6) / (a.std() + 1e-6)
        out[:, :, c] = np.clip((image[:, :, c].astype(np.float32) - a.mean()) * gain + r.mean(), 0, 255)
    return out


def saturated_mask(image, level=250, grow=9):
    """Doymuş pikseller: gerçek değeri bilinmediğinden karşılaştırmaya katılmaz."""
    mask = (image.max(axis=2) >= level).astype(np.uint8) * 255
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)))


def tolerant_absdiff(a, r, tolerance):
    """Testin, referansın yerel min-maks aralığının dışına ne kadar taştığı.

    AOI sistemlerindeki tasarım kuralı denetiminin basit hâli: referans gri
    tonlamalı genleşme ve aşınma ile bir "izin verilen aralığa" dönüştürülür.
    Hizalama hataları kenarlarda bu aralıkta kalır, gerçek kusur aralığın dışına çıkar.
    """
    if tolerance <= 0:
        return cv2.absdiff(a, r)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tolerance + 1, 2 * tolerance + 1))
    high, low = cv2.dilate(r, k), cv2.erode(r, k)
    return cv2.max(cv2.subtract(a, high), cv2.subtract(low, a))


def difference_map(aligned, reference, params):
    """Renk kanalları arasındaki en büyük fark.

    Yol/alt tabaka farkı yeşil kanalda, gümüş ped/delik farkı kırmızı ve mavi
    kanalda belirgindir; bu yüzden griye çevirmek yerine kanalların en büyüğü alınır.
    """
    a = preprocess(aligned, params.blur, params.filter)
    r = preprocess(reference, params.blur, params.filter)
    if params.channels == "gray":
        a, r = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)
        return tolerant_absdiff(a, r, params.tolerance)
    return tolerant_absdiff(a, r, params.tolerance).max(axis=2)


def binarize(diff, valid, params, ignore=None):
    """Fark görüntüsünü ikili maskeye çevirir ve morfolojik olarak temizler."""
    d = diff.copy()
    if ignore is not None:
        d[ignore > 0] = 0
    if valid is not None:
        d[cv2.erode(valid, np.ones((15, 15), np.uint8)) == 0] = 0
    if params.border > 0:
        b = params.border
        d[:b] = 0; d[-b:] = 0; d[:, :b] = 0; d[:, -b:] = 0

    if params.method == "fixed":
        _, mask = cv2.threshold(d, params.threshold, 255, cv2.THRESH_BINARY)
    elif params.method == "adaptive":
        mask = cv2.adaptiveThreshold(d, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 101, -params.min_threshold)
    else:
        t, _ = cv2.threshold(d, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, mask = cv2.threshold(d, max(t, params.min_threshold), 255, cv2.THRESH_BINARY)

    if params.open_size > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (params.open_size, params.open_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    if params.close_size > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (params.close_size, params.close_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    return mask


def extract_regions(mask, params):
    """Bağlı bileşenleri kusur bölgelerine çevirir; yakın parçalar birleştirilir."""
    if params.merge_gap > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (params.merge_gap, params.merge_gap))
        grouped = cv2.dilate(mask, k)
    else:
        grouped = mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)

    regions = []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        part = ((labels[y:y + h, x:x + w] == i) & (mask[y:y + h, x:x + w] > 0)).astype(np.uint8) * 255
        area = int(cv2.countNonZero(part))
        if area < params.min_area or area > params.max_area:
            continue
        ys, xs = np.nonzero(part)
        x0, x1 = x + int(xs.min()), x + int(xs.max()) + 1
        y0, y1 = y + int(ys.min()), y + int(ys.max()) + 1
        regions.append(Region(box=(x0, y0, x1, y1), mask=part[ys.min():ys.max() + 1, xs.min():xs.max() + 1], area=area))
    return regions


def detect(aligned, reference, valid=None, params=None, ignore=None):
    params = params or DetectParams()
    diff = difference_map(aligned, reference, params)
    mask = binarize(diff, valid, params, ignore)
    return extract_regions(mask, params), diff, mask
