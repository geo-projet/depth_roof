"""Segmentation simple de la neige.

La neige est peu saturée et plus claire que le mur du bâtiment, alors que le
gravier du toit est nettement plus sombre (~0.3x la luminosité du mur). Le
seuil est donc relatif à la luminosité médiane du mur (``ref_v``), ce qui
rend la segmentation robuste aux journées sombres/couvertes.
Mesures sur la série : gravier ≈ 0.3 x mur, neige ≈ 1.3 – 2 x mur.
"""
from __future__ import annotations

import cv2
import numpy as np


def snow_mask(bgr: np.ndarray, ref_v: float | None = None, v_rel_min: float = 0.8,
              s_max: int = 60, shadow_v_rel_min: float = 0.6, shadow_s_max: int = 90,
              v_min: int = 150, open_kernel: int = 7) -> np.ndarray:
    """Masque booléen de neige.

    ref_v : luminosité (V HSV) de référence, ex. médiane du mur. Si None, on
            utilise le seuil absolu ``v_min``.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    v = v.astype(np.float32)
    if ref_v:
        lit_thr, shadow_thr = v_rel_min * ref_v, shadow_v_rel_min * ref_v
    else:
        lit_thr, shadow_thr = v_min, 0.6 * v_min
    lit = (v >= lit_thr) & (s <= s_max)
    # Neige à l'ombre : plus sombre, teinte bleue (H OpenCV ~ 90-130).
    shadow = (v >= shadow_thr) & (s <= shadow_s_max) & (h >= 90) & (h <= 130)
    m = (lit | shadow).astype(np.uint8)
    if open_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    return m.astype(bool)
