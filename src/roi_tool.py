"""Outil de définition des zones (ROI) sur l'image de référence.

* Aperçu des ROI actuelles :  python -m src.roi_tool --preview
* Dessiner une ROI :          python -m src.roi_tool --set rois.measure.front
                              python -m src.roi_tool --set rois.static --append
  Clic gauche = ajouter un sommet, clic droit = retirer le dernier,
  Entrée = valider le polygone, Échap = annuler.
  Les coordonnées sont en pixels de l'image pleine résolution.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .config import load_config, save_config

COLORS = {"roof_plane": (255, 0, 255), "wall_plane": (255, 255, 0), "static": (0, 255, 0),
          "registration": (0, 128, 255), "scale": (0, 0, 255), "measure": (0, 200, 255)}


def draw_rois(img: np.ndarray, cfg: dict) -> np.ndarray:
    out = img.copy()

    def poly(polys, col, label):
        for p in polys or []:
            pts = np.asarray(p, np.int32)
            cv2.polylines(out, [pts], True, col, 3)
            cv2.putText(out, label, tuple(int(v) for v in pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)

    r = cfg["rois"]
    for k in ("roof_plane", "wall_plane", "static", "registration"):
        poly(r.get(k), COLORS[k], k)
    for name, polys in r["measure"].items():
        poly(polys, COLORS["measure"], f"measure:{name}")
    poly(cfg["scale"].get("roi"), COLORS["scale"], "scale")
    return out


def draw_polygon(img: np.ndarray, scale: float) -> list[list[int]] | None:
    pts: list[tuple[int, int]] = []
    win = "ROI (Entree=valider, Echap=annuler, clic droit=retirer)"
    small = cv2.resize(img, None, fx=scale, fy=scale)

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pts.append((int(x / scale), int(y / scale)))
        elif ev == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop()

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        view = small.copy()
        if pts:
            p = (np.asarray(pts) * scale).astype(np.int32)
            cv2.polylines(view, [p], len(pts) > 2, (0, 255, 255), 2)
        cv2.imshow(win, view)
        k = cv2.waitKey(30) & 0xFF
        if k in (13, 10) and len(pts) >= 3:
            cv2.destroyWindow(win)
            return [list(p) for p in pts]
        if k == 27:
            cv2.destroyWindow(win)
            return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--image", help="Image (défaut : reference.image)")
    ap.add_argument("--preview", action="store_true", help="Écrire results/rois_preview.jpg")
    ap.add_argument("--set", help="Clé à définir, ex. rois.measure.front ou scale.roi")
    ap.add_argument("--append", action="store_true", help="Ajouter le polygone au lieu de remplacer")
    ap.add_argument("--display-scale", type=float, default=0.6)
    args = ap.parse_args()

    cfg = load_config(args.config)
    img = cv2.imread(args.image or cfg["reference"]["image"])
    if args.preview or not args.set:
        out = Path(cfg["paths"]["results_dir"]) / "rois_preview.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), draw_rois(img, cfg))
        print(f"Aperçu : {out}")
        return

    poly = draw_polygon(img, args.display_scale)
    if poly is None:
        print("Annulé.")
        return
    node = cfg
    *parents, leaf = args.set.split(".")
    for k in parents:
        node = node.setdefault(k, {})
    node[leaf] = (node.get(leaf) or []) + [poly] if args.append else [poly]
    save_config(cfg, args.config)
    print(f"{args.set} <- {poly}")


if __name__ == "__main__":
    main()
