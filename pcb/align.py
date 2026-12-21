"""Test görüntüsünü referans karta hizalama: ORB + RANSAC + homografi."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Alignment:
    image: np.ndarray    # referans koordinatlarına taşınmış test görüntüsü
    valid: np.ndarray    # test görüntüsünden gelen pikseller (taşınan alan dışı 0)
    homography: np.ndarray
    inliers: int
    matches: int


def _to_gray_small(image, scale):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def _estimate(test, ref, scale, n_features, ransac_px):
    orb = cv2.ORB_create(nfeatures=n_features)
    kp_t, des_t = orb.detectAndCompute(_to_gray_small(test, scale), None)
    kp_r, des_r = orb.detectAndCompute(_to_gray_small(ref, scale), None)
    if des_t is None or des_r is None:
        raise ValueError("Öznitelik bulunamadı")

    # Lowe oran testi ile belirsiz eşleşmeler elenir.
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(des_t, des_r, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 10:
        raise ValueError(f"Yetersiz eşleşme: {len(good)}")

    src = np.float32([kp_t[m.queryIdx].pt for m in good]) / scale
    dst = np.float32([kp_r[m.trainIdx].pt for m in good]) / scale
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px)
    if H is None:
        raise ValueError("Homografi hesaplanamadı")
    return H, int(mask.sum()), len(good)


def align(test, ref, scale=0.5, n_features=10000, ransac_px=3.0):
    """Test görüntüsünü referansa hizalar.

    ORB ile kaba homografi bulunur, ardından ECC ile piksel altı hassasiyete
    getirilir. Fark görüntüsünde birkaç piksellik kayma bile her yol kenarında
    sahte kusur ürettiği için ikinci adım gereklidir.
    """
    H, inliers, matches = _estimate(test, ref, scale, n_features, ransac_px)

    h, w = ref.shape[:2]
    refine = 0.25
    small_ref = _to_gray_small(ref, refine)
    warped = cv2.warpPerspective(test, H, (w, h), flags=cv2.INTER_LINEAR)
    small_warp = _to_gray_small(warped, refine)
    affine = np.eye(2, 3, dtype=np.float32)
    try:
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-6)
        _, affine = cv2.findTransformECC(small_ref, small_warp, affine, cv2.MOTION_AFFINE, criteria, None, 5)
        # ECC, küçültülmüş görüntüde çalıştı: öteleme tam ölçeğe taşınır.
        correction = np.vstack([affine, [0, 0, 1]]).astype(np.float64)
        S = np.diag([refine, refine, 1.0])
        correction = np.linalg.inv(S) @ correction @ S
        # ECC referans->test yönünde dönüşüm verir, tersi uygulanır.
        H = np.linalg.inv(correction) @ H
    except cv2.error:
        pass  # ECC yakınsamazsa ORB sonucu kullanılır.

    image = cv2.warpPerspective(test, H, (w, h), flags=cv2.INTER_LINEAR)
    full = np.full(test.shape[:2], 255, np.uint8)
    valid = cv2.warpPerspective(full, H, (w, h), flags=cv2.INTER_NEAREST)
    return Alignment(image=image, valid=valid, homography=H, inliers=inliers, matches=matches)


def corner_error(H, shape, H_true=None):
    """Homografinin görüntü köşelerindeki ortalama hatası (piksel)."""
    h, w = shape[:2]
    pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    target = pts if H_true is None else cv2.perspectiveTransform(pts, H_true)
    moved = cv2.perspectiveTransform(pts, H)
    return float(np.linalg.norm(moved - target, axis=2).mean())
