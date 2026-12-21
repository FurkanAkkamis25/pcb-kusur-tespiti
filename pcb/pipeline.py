"""Uçtan uca kusur muayene hattı."""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .align import align
from .classify import BoardModel, features_to_vector, region_features, rule_classify
from .dataset import CLASSES, CLASSES_TR
from .detect import DetectParams, detect, match_brightness, saturated_mask

COLORS = {  # BGR
    "missing_hole": (60, 60, 255),
    "mouse_bite": (0, 165, 255),
    "open_circuit": (0, 255, 255),
    "short": (255, 80, 200),
    "spur": (255, 200, 0),
    "spurious_copper": (255, 255, 255),
}
BOX_PADDING = 20  # dev kartlarında ayarlandı: etiket kutuları kusurun etrafında geniş çizilmiş
MAX_RESIDUAL = 4.0  # hizalama sonrası ortalama gri fark; dev'de normal kartlar ~1-2, bozuk çekim ~8


@dataclass
class Result:
    regions: list
    aligned: np.ndarray
    diff: np.ndarray
    mask: np.ndarray
    inliers: int
    residual: float = 0.0

    @property
    def reliable(self):
        """Hizalama sonrası kart hâlâ referanstan genel olarak farklıysa sonuç güvenilmezdir."""
        return self.residual <= MAX_RESIDUAL


def inspect(image, board, params=None, classifier=None, do_align=True, normalize=True):
    """Test görüntüsünü muayene eder; her bölge için kutu ve sınıf döndürür."""
    params = params or DetectParams()
    if do_align:
        al = align(image, board.reference)
        aligned, valid, inliers = al.image, al.valid, al.inliers
    else:
        aligned, valid, inliers = image, None, 0
    ignore = saturated_mask(aligned)
    if normalize:
        aligned = match_brightness(aligned, board.reference, valid)
    regions, diff, mask = detect(aligned, board.reference, valid, params, ignore)
    for r in regions:
        r.features = region_features(r, aligned, board)
        if classifier is None:
            r.label = rule_classify(r.features)
        else:
            r.label = CLASSES[int(classifier.predict(features_to_vector(r.features).reshape(1, -1))[0])]
    gray = cv2.absdiff(cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY), cv2.cvtColor(board.reference, cv2.COLOR_BGR2GRAY))
    residual = float(gray.mean() if valid is None else gray[valid > 0].mean())
    return Result(regions, aligned, diff, mask, inliers, residual)


def padded(box, pad=BOX_PADDING, shape=None):
    x0, y0, x1, y1 = box
    x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    if shape is not None:
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, shape[1]), min(y1, shape[0])
    return (x0, y0, x1, y1)


def _font(size):
    from matplotlib import font_manager
    return ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), size)


def draw(image, regions, thickness=None, font_size=None):
    """Kusurları kutu ve Türkçe etiketle çizer; boyutlar görüntü genişliğine göre ölçeklenir."""
    scale = max(image.shape[:2]) / 1000
    thickness = thickness or max(2, round(2 * scale))
    font = _font(font_size or max(14, round(21 * scale)))
    out = image.copy()
    for r in regions:
        x0, y0, x1, y1 = padded(r.box, shape=image.shape)
        cv2.rectangle(out, (x0, y0), (x1, y1), COLORS.get(r.label, (0, 255, 0)), thickness)
    canvas = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    pen = ImageDraw.Draw(canvas)
    for r in regions:
        x0, y0, x1, y1 = padded(r.box, shape=image.shape)
        text = CLASSES_TR.get(r.label, r.label)
        left, top, right, bottom = pen.textbbox((0, 0), text, font=font)
        w, h, m = right - left, bottom - top, max(3, thickness)
        ty = y0 - h - 2 * m if y0 - h - 2 * m > 0 else y1
        tx = min(x0, image.shape[1] - w - 2 * m)
        pen.rectangle((tx, ty, tx + w + 2 * m, ty + h + 2 * m), fill=(16, 20, 18))
        b, g, rd = COLORS.get(r.label, (0, 255, 0))
        pen.text((tx + m - left, ty + m - top), text, font=font, fill=(rd, g, b))
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def load_board(reference_path):
    reference = cv2.imread(reference_path)
    if reference is None:
        raise FileNotFoundError(reference_path)
    return BoardModel(reference)
