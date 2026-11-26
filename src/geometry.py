"""Géométrie : back-projection, plans, alignement affine des disparités.

Conventions
-----------
* La disparité ``d`` du modèle est relative : ``1/Z = a*d + b`` (a, b inconnus).
  On écrit ``Z = s / (d + beta)``. ``beta`` (décalage) est estimé sur l'image de
  référence par contraintes géométriques (toit plan, mur plan, toit ⟂ mur) ;
  ``s`` (échelle métrique) par une dimension connue.
* Repère caméra : x à droite, y vers le bas, z vers l'avant.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


# --------------------------------------------------------------------- masques
def polygons_mask(shape: tuple[int, int], polygons: list) -> np.ndarray:
    """Masque booléen à partir d'une liste de polygones [[x, y], ...]."""
    m = np.zeros(shape[:2], np.uint8)
    for poly in polygons or []:
        cv2.fillPoly(m, [np.asarray(poly, np.int32)], 1)
    return m.astype(bool)


# ----------------------------------------------------------------- intrinsèques
@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_hfov(cls, width: int, height: int, hfov_deg: float) -> "Intrinsics":
        f = (width / 2) / np.tan(np.deg2rad(hfov_deg) / 2)
        return cls(f, f, width / 2, height / 2)

    def rays(self, shape: tuple[int, int]) -> np.ndarray:
        """Rayons (x/z, y/z, 1) pour chaque pixel, forme (H, W, 3)."""
        h, w = shape[:2]
        u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        return np.dstack([(u - self.cx) / self.fx, (v - self.cy) / self.fy, np.ones_like(u)])


def disparity_to_depth(disp: np.ndarray, beta: float, scale: float = 1.0) -> np.ndarray:
    return scale / np.maximum(disp + beta, 1e-6)


def backproject(depth: np.ndarray, rays: np.ndarray) -> np.ndarray:
    return rays * depth[..., None]


# ------------------------------------------------------------------------ plans
def fit_plane(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Plan des moindres carrés : n·X = c, |n| = 1."""
    centroid = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centroid, full_matrices=False)
    n = vt[-1]
    return n, float(n @ centroid)


def fit_plane_ransac(points: np.ndarray, thresh: float, iters: int = 300,
                     rng: np.random.Generator | None = None) -> tuple[np.ndarray, float, np.ndarray]:
    """RANSAC + raffinement. ``thresh`` dans les unités des points."""
    rng = rng or np.random.default_rng(0)
    best_inl, n_pts = None, len(points)
    for _ in range(iters):
        p = points[rng.choice(n_pts, 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n /= norm
        inl = np.abs(points @ n - n @ p[0]) < thresh
        if best_inl is None or inl.sum() > best_inl.sum():
            best_inl = inl
    n, c = fit_plane(points[best_inl])
    return n, c, best_inl


def orient_up(n: np.ndarray, c: float) -> tuple[np.ndarray, float]:
    """Oriente la normale du toit vers la caméra (vers le « haut »).

    Avec n·X = c et la caméra à l'origine, la caméra est du côté où n·X - c = -c.
    On veut que la caméra (au-dessus du toit) ait une hauteur positive, donc c < 0.
    """
    return (-n, -c) if c > 0 else (n, c)


def height_above_plane(points: np.ndarray, n: np.ndarray, c: float) -> np.ndarray:
    """Hauteur signée (positive au-dessus du toit, côté caméra)."""
    return points @ n - c


# ------------------------------------------------------- calibration référence
def _plane_rms(pts: np.ndarray) -> tuple[float, np.ndarray]:
    n, c = fit_plane(pts)
    r = pts @ n - c
    return float(np.sqrt(np.mean(r ** 2)) / np.median(pts[:, 2])), n


def estimate_beta(disp: np.ndarray, rays: np.ndarray, roof_mask: np.ndarray,
                  wall_mask: np.ndarray | None = None, n_samples: int = 4000,
                  w_ortho: float = 1.0) -> tuple[float, dict]:
    """Cherche le décalage ``beta`` qui rend le toit (et le mur) plans et orthogonaux.

    L'objectif est invariant à l'échelle ``s`` : résidus normalisés par la
    profondeur + |cos(angle toit/mur)|.
    """
    rng = np.random.default_rng(0)

    def sample(mask):
        idx = np.flatnonzero(mask)
        return idx if len(idx) <= n_samples else rng.choice(idx, n_samples, replace=False)

    ridx = sample(roof_mask)
    widx = sample(wall_mask) if wall_mask is not None and wall_mask.any() else None
    flat_rays = rays.reshape(-1, 3)
    flat_d = disp.reshape(-1)
    d_med = float(np.median(flat_d[ridx]))
    d_min = float(flat_d[ridx].min()) if widx is None else float(min(flat_d[ridx].min(), flat_d[widx].min()))

    # Recherche log sur beta > -d_min (profondeurs positives).
    candidates = -d_min + d_med * np.logspace(-2.5, 2.5, 200)
    best = (np.inf, None, None)
    for beta in candidates:
        z_r = 1.0 / (flat_d[ridx] + beta)
        cost, n_roof = _plane_rms(flat_rays[ridx] * z_r[:, None])
        ortho = 0.0
        if widx is not None:
            z_w = 1.0 / (flat_d[widx] + beta)
            c_w, n_wall = _plane_rms(flat_rays[widx] * z_w[:, None])
            ortho = abs(float(n_roof @ n_wall))
            cost += c_w + w_ortho * ortho
        if cost < best[0]:
            best = (cost, beta, ortho)
    return float(best[1]), {"cost": float(best[0]), "cos_roof_wall": best[2]}


# ------------------------------------------------------ alignement disparités
def align_affine(src: np.ndarray, dst: np.ndarray, mask: np.ndarray,
                 n_iter: int = 10, max_samples: int = 50000) -> tuple[float, float]:
    """Trouve (alpha, gamma) tels que alpha*src + gamma ≈ dst sur ``mask``.

    Moindres carrés repondérés (Huber) pour résister à la vapeur, aux reflets…
    """
    idx = np.flatnonzero(mask)
    if len(idx) > max_samples:
        idx = np.random.default_rng(0).choice(idx, max_samples, replace=False)
    x, y = src.reshape(-1)[idx], dst.reshape(-1)[idx]
    A = np.stack([x, np.ones_like(x)], 1)
    w = np.ones_like(x)
    for _ in range(n_iter):
        sw = np.sqrt(w)
        sol, *_ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)
        r = y - A @ sol
        k = 1.345 * 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
        w = np.minimum(1.0, k / np.maximum(np.abs(r), 1e-12))
    return float(sol[0]), float(sol[1])


# ------------------------------------------------------------- recalage image
def register_to_reference(img: np.ndarray, ref: np.ndarray, mask: np.ndarray,
                          n_features: int = 4000, min_inliers: int = 30
                          ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Recale ``img`` sur ``ref`` (petits mouvements de caméra).

    Transformation affine partielle (rotation, translation, échelle) estimée
    par ORB + RANSAC sur la zone statique. Retourne (image recalée, matrice,
    masque des pixels valides — ceux qui étaient dans le champ de ``img``).
    """
    full = np.ones(ref.shape[:2], bool)
    orb = cv2.ORB_create(n_features)
    # CLAHE : rend les points ORB plus stables en contre-jour / temps sombre.
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    g1 = clahe.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    g2 = clahe.apply(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY))
    m8 = mask.astype(np.uint8) * 255
    k1, d1 = orb.detectAndCompute(g1, m8)
    k2, d2 = orb.detectAndCompute(g2, m8)
    if d1 is None or d2 is None:
        return img, None, full
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    if len(matches) < min_inliers:
        return img, None, full
    p1 = np.float32([k1[m.queryIdx].pt for m in matches])
    p2 = np.float32([k2[m.trainIdx].pt for m in matches])
    M, inl = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None or inl.sum() < min_inliers:
        return img, None, full
    h, w = ref.shape[:2]
    warped = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    valid = cv2.warpAffine(np.ones(img.shape[:2], np.uint8), M, (w, h), flags=cv2.INTER_NEAREST,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = cv2.erode(valid, np.ones((15, 15), np.uint8)).astype(bool)
    return warped, M, valid
