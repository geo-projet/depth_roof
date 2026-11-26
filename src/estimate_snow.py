"""Pipeline principal : estimation de l'épaisseur de neige sur le toit.

Étapes pour chaque image :
 1. recalage sur l'image de référence (caméra fixe, petits mouvements) ;
 2. disparité relative par Depth Anything V2 Small (ONNX) ;
 3. alignement affine de la disparité sur celle de la référence (zones statiques) ;
 4. conversion en profondeur métrique (calibration de la référence) puis en
    nuage de points 3D ;
 5. hauteur de chaque point au-dessus du plan du toit de référence ;
 6. statistiques par zone de mesure, restreintes aux pixels « neige ».

Usage :
    python -m src.estimate_snow --config config.yaml
    python -m src.estimate_snow --images chemin/photo.jpg   # une ou plusieurs images
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import geometry as geo
from .config import load_config
from .depth_model import DepthEstimator, colorize, download_model
from .select_images import parse_timestamp
from .snow_mask import snow_mask


# ------------------------------------------------------------------ calibration
@dataclass
class Calibration:
    ref_bgr: np.ndarray
    ref_disp: np.ndarray
    rays: np.ndarray
    beta: float
    scale: float
    normal: np.ndarray
    offset: float
    info: dict

    def heights(self, disp_aligned: np.ndarray) -> np.ndarray:
        depth = geo.disparity_to_depth(disp_aligned, self.beta, self.scale)
        pts = geo.backproject(depth, self.rays)
        return geo.height_above_plane(pts.reshape(-1, 3), self.normal, self.offset).reshape(depth.shape)


def calibrate(cfg: dict, est: DepthEstimator) -> Calibration:
    ref_path = Path(cfg["reference"]["image"])
    ref = cv2.imread(str(ref_path))
    if ref is None:
        raise FileNotFoundError(ref_path)
    h, w = ref.shape[:2]
    rois = cfg["rois"]
    disp = est.predict(ref)
    K = geo.Intrinsics.from_hfov(w, h, cfg["camera"]["hfov_deg"])
    rays = K.rays((h, w))

    roof = geo.polygons_mask((h, w), rois["roof_plane"])
    wall = geo.polygons_mask((h, w), rois.get("wall_plane"))
    beta, info = geo.estimate_beta(disp, rays, roof, wall)

    # Plan du toit (unités arbitraires, s = 1) par RANSAC.
    pts = geo.backproject(geo.disparity_to_depth(disp, beta), rays).reshape(-1, 3)
    roof_pts = pts[roof.reshape(-1)]
    thresh = 0.01 * float(np.median(roof_pts[:, 2]))
    n, c, inl = geo.fit_plane_ransac(roof_pts, thresh)
    n, c = geo.orient_up(n, c)

    # Échelle métrique.
    sc = cfg["scale"]
    if sc["type"] == "point_height":
        m = geo.polygons_mask((h, w), sc["roi"]).reshape(-1)
        h_unit = float(np.median(geo.height_above_plane(pts[m], n, c)))
        scale = sc["height_m"] / h_unit
    elif sc["type"] == "camera_height":
        scale = sc["height_m"] / (-c)
    else:
        raise ValueError(f"scale.type inconnu : {sc['type']}")

    info.update(beta=beta, scale=scale, roof_inlier_ratio=float(inl.mean()),
                camera_height_m=float(-c * scale),
                roof_tilt_deg=float(np.degrees(np.arccos(abs(n[1])))))
    # Le plan n·X = c est exprimé en unités s = 1 ; en mètres, c devient c * scale.
    return Calibration(ref, disp, rays, beta, scale, n, c * scale, info)


# ------------------------------------------------------------------- une image
def process_image(path: Path, cfg: dict, est: DepthEstimator, cal: Calibration,
                  masks: dict) -> tuple[dict, dict]:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    if img.shape[:2] != cal.ref_bgr.shape[:2]:
        img = cv2.resize(img, cal.ref_bgr.shape[1::-1])

    # La profondeur est calculée sur l'image brute (cadrage complet), puis la
    # carte est recalée dans le repère de la référence avec la même transformation.
    disp = est.predict(img)
    reg_M, valid = None, np.ones(img.shape[:2], bool)
    if cfg["registration"]["enabled"]:
        img, reg_M, valid = geo.register_to_reference(img, cal.ref_bgr, masks["registration"])
        if reg_M is not None:
            h, w = img.shape[:2]
            disp = cv2.warpAffine(disp, reg_M, (w, h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
    alpha, gamma = geo.align_affine(disp, cal.ref_disp, masks["static"] & valid)
    heights = cal.heights(alpha * disp + gamma)

    # Seuil de neige relatif à la luminosité du mur (robuste aux jours sombres).
    wall = masks["wall"] & valid
    ref_v = float(np.median(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2][wall])) if wall.any() else None
    snow = snow_mask(img, ref_v=ref_v, **cfg["snow_mask"]) & valid

    # Contrôle qualité : caméra déplacée (recalage impossible) ou alignement aberrant.
    qc = cfg["quality"]
    if cfg["registration"]["enabled"] and reg_M is None:
        status = "camera_moved"
    elif not (qc["alpha_min"] <= alpha <= qc["alpha_max"]):
        status = "bad_alignment"
    else:
        status = "ok"

    ts = parse_timestamp(path.name)
    row = {
        "date": ts.date().isoformat() if ts else "",
        "timestamp": ts.isoformat() if ts else "",
        "file": path.name,
        "status": status,
        "registered": reg_M is not None,
        "shift_x_px": round(float(reg_M[0, 2]), 1) if reg_M is not None else 0.0,
        "shift_y_px": round(float(reg_M[1, 2]), 1) if reg_M is not None else 0.0,
        "align_alpha": round(alpha, 4),
        "align_gamma": round(gamma, 4),
        "wall_v": round(ref_v, 1) if ref_v else None,
        "inference_s": round(est.last_inference_s, 3),
    }
    min_frac = cfg["measure"]["min_snow_fraction"]
    for name, m in masks["measure"].items():
        m = m & valid
        roi_snow = m & snow
        frac = float(roi_snow.sum() / max(m.sum(), 1))
        if roi_snow.sum() >= 50:
            p25, p50, p75 = np.percentile(heights[roi_snow] * 100, [25, 50, 75])
        else:
            p25 = p50 = p75 = float("nan")
        row[f"{name}_valid_frac"] = round(float(m.sum() / max(masks["measure"][name].sum(), 1)), 3)
        row[f"{name}_snow_frac"] = round(frac, 3)
        row[f"{name}_h_med_cm"] = round(float(p50), 1)
        row[f"{name}_h_p25_cm"] = round(float(p25), 1)
        row[f"{name}_h_p75_cm"] = round(float(p75), 1)
        if status != "ok" or m.sum() < 0.2 * masks["measure"][name].sum():
            depth = float("nan")  # image rejetée ou zone hors champ après recalage
        elif frac >= min_frac:
            depth = round(max(float(p50), 0.0), 1)
        else:
            depth = 0.0
        row[f"{name}_depth_cm"] = depth
    return row, {"img": img, "disp": disp, "heights": heights, "snow": snow, "valid": valid}


# --------------------------------------------------------------------- debug
def debug_image(maps: dict, masks: dict, row: dict, vmax_cm: float) -> np.ndarray:
    img, h = maps["img"].copy(), maps["heights"] * 100
    measure_all = np.zeros(h.shape, bool)
    for m in masks["measure"].values():
        measure_all |= m
    sel = measure_all & maps["snow"]
    hn = np.clip(h / vmax_cm, 0, 1)
    color = cv2.applyColorMap((hn * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[sel] = (0.45 * img[sel] + 0.55 * color[sel]).astype(np.uint8)
    img[~maps["valid"]] = (img[~maps["valid"]] * 0.3).astype(np.uint8)
    for name, key, col in (("static", "static", (0, 255, 0)), ("measure", None, (0, 200, 255))):
        ms = masks["measure"].values() if key is None else [masks[key]]
        for m in ms:
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cnts, -1, col, 2)
    y = 40
    for name in masks["measure"]:
        txt = f"{name}: {row[f'{name}_depth_cm']:.0f} cm (neige {row[f'{name}_snow_frac']*100:.0f}%)"
        if row["status"] != "ok":
            txt = f"{name}: rejetee ({row['status']})"
        cv2.putText(img, txt, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 5)
        cv2.putText(img, txt, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
        y += 42
    cv2.putText(img, row["timestamp"], (20, img.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    out = np.hstack([img, colorize(maps["disp"])])
    return cv2.resize(out, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)


def plot_series(rows: list[dict], names: list[str], out_path: Path, gt: dict | None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dates = [datetime.fromisoformat(r["timestamp"]) for r in rows]
    fig, ax = plt.subplots(figsize=(12, 5))
    for n in names:
        ax.plot(dates, [r[f"{n}_depth_cm"] for r in rows], marker="o", ms=3, label=n)
    if gt:
        gd = sorted(gt.items())
        ax.plot([datetime.fromisoformat(d) for d, _ in gd], [v for _, v in gd], "k*", ms=9, label="mesure terrain")
    ax.set_ylabel("Épaisseur de neige estimée (cm)")
    ax.set_title("Épaisseur de neige sur le toit — images de midi")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def load_ground_truth(path: Path) -> dict | None:
    """CSV optionnel : colonnes ``date`` (AAAA-MM-JJ) et ``snow_depth_cm``."""
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return {r["date"]: float(r["snow_depth_cm"]) for r in csv.DictReader(f)}


# ---------------------------------------------------------------------- main
def build_masks(cfg: dict, shape) -> dict:
    rois = cfg["rois"]
    static = geo.polygons_mask(shape, rois["static"])
    reg = geo.polygons_mask(shape, rois.get("registration") or rois["static"])
    measure = {k: geo.polygons_mask(shape, v) for k, v in rois["measure"].items()}
    wall = geo.polygons_mask(shape, rois["wall_plane"])
    return {"static": static, "registration": reg, "measure": measure, "wall": wall}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--images", nargs="*", help="Images à traiter (sinon noon_index.csv)")
    ap.add_argument("--limit", type=int, help="Ne traiter que les N premières images")
    ap.add_argument("--no-debug", action="store_true", help="Ne pas écrire les images de débogage")
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = cfg["paths"]
    out_dir = Path(paths["results_dir"])
    dbg_dir = out_dir / "debug"
    dbg_dir.mkdir(parents=True, exist_ok=True)

    m = cfg["model"]
    model_path = download_model(paths["model_dir"], m["variant"])
    est = DepthEstimator(model_path, m["input_size"], m.get("threads"), m.get("use_gpu", False))
    print(f"Modèle : {model_path.name} (entrée {est.input_size} px)")

    cal = calibrate(cfg, est)
    print("Calibration :", json.dumps({k: round(v, 4) if isinstance(v, float) else v
                                       for k, v in cal.info.items()}))
    with open(out_dir / "calibration.json", "w", encoding="utf-8") as f:
        json.dump(cal.info, f, indent=2)
    masks = build_masks(cfg, cal.ref_bgr.shape)

    if args.images:
        images = [Path(p) for p in args.images]
    else:
        with open(Path(paths["noon_dir"]) / "noon_index.csv", encoding="utf-8") as f:
            images = [Path(r["path"]) for r in csv.DictReader(f)]
    if args.limit:
        images = images[: args.limit]

    rows = []
    t0 = time.perf_counter()
    for i, p in enumerate(images, 1):
        try:
            row, maps = process_image(p, cfg, est, cal, masks)
        except Exception as e:  # noqa: BLE001 — on continue sur les autres images
            print(f"[{i}/{len(images)}] {p.name} : ERREUR {e}")
            continue
        rows.append(row)
        summary = ", ".join(f"{n}={row[f'{n}_depth_cm']:.0f} cm" for n in masks["measure"])
        if row["status"] != "ok":
            summary = f"REJETÉE ({row['status']})"
        print(f"[{i}/{len(images)}] {p.name} : {summary} (inférence {row['inference_s']:.2f} s)")
        if not args.no_debug:
            cv2.imwrite(str(dbg_dir / f"{p.stem}.jpg"),
                        debug_image(maps, masks, row, cfg["measure"]["vmax_cm"]))
    print(f"Terminé : {len(rows)} images en {time.perf_counter() - t0:.0f} s")
    if not rows:
        return

    csv_path = out_dir / "snow_depth.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Résultats : {csv_path}")

    gt = load_ground_truth(Path(cfg["paths"].get("ground_truth", "ground_truth.csv")))
    names = list(masks["measure"])
    if gt:
        main_roi = cfg["measure"]["main_roi"]
        err = [abs(r[f"{main_roi}_depth_cm"] - gt[r["date"]]) for r in rows if r["date"] in gt]
        if err:
            print(f"MAE ({main_roi}) vs terrain : {np.mean(err):.1f} cm sur {len(err)} dates")
    if all(r["timestamp"] for r in rows):
        plot_series(rows, names, out_dir / "snow_depth.png", gt)
        print(f"Graphique : {out_dir / 'snow_depth.png'}")


if __name__ == "__main__":
    main()
