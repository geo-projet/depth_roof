"""Sélection d'une image par jour, la plus proche de midi.

Les fichiers sont nommés ``photo_cap1_AAAAMMJJHHMMSS.jpg``.

Usage :
    python -m src.select_images --config config.yaml
    python -m src.select_images --src "C:/.../toit_hilton_pi1" --out data/noon --copy
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
from datetime import datetime, time, timedelta
from pathlib import Path

from .config import load_config

FILENAME_RE = re.compile(r"^photo_cap1_(\d{14})\.jpe?g$", re.IGNORECASE)


def parse_timestamp(name: str) -> datetime | None:
    """Retourne la date/heure encodée dans le nom de fichier, ou None."""
    m = FILENAME_RE.match(name)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y%m%d%H%M%S")
    except ValueError:
        return None


def select_noon_images(src_dir: Path, target: time = time(12, 0),
                       window_min: int = 30) -> list[tuple[datetime, Path]]:
    """Pour chaque jour, garde l'image la plus proche de ``target`` (± window_min)."""
    best: dict = {}
    window = timedelta(minutes=window_min)
    for p in src_dir.iterdir():
        if not p.is_file():
            continue
        ts = parse_timestamp(p.name)
        if ts is None:
            continue
        delta = abs(ts - datetime.combine(ts.date(), target))
        if delta > window:
            continue
        cur = best.get(ts.date())
        if cur is None or delta < cur[0]:
            best[ts.date()] = (delta, ts, p)
    return [(ts, p) for _, (_, ts, p) in sorted(best.items())]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--src", help="Répertoire source (sinon config.paths.images_dir)")
    ap.add_argument("--out", help="Répertoire de sortie (sinon config.paths.noon_dir)")
    ap.add_argument("--window", type=int, help="Fenêtre en minutes autour de midi")
    ap.add_argument("--copy", action="store_true", help="Copier les images dans --out")
    args = ap.parse_args()

    cfg = load_config(args.config)
    src = Path(args.src or cfg["paths"]["images_dir"])
    out = Path(args.out or cfg["paths"]["noon_dir"])
    window = args.window or cfg["selection"]["window_minutes"]
    hh, mm = (int(x) for x in cfg["selection"]["target_time"].split(":"))

    selected = select_noon_images(src, time(hh, mm), window)
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / "noon_index.csv"
    with open(index_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "timestamp", "path"])
        for ts, p in selected:
            dst = p
            if args.copy:
                dst = out / p.name
                if not dst.exists():
                    shutil.copy2(p, dst)
            w.writerow([ts.date().isoformat(), ts.isoformat(), str(dst)])

    print(f"{len(selected)} images sélectionnées -> {index_path}")
    if selected:
        print(f"  du {selected[0][0]:%Y-%m-%d} au {selected[-1][0]:%Y-%m-%d}")


if __name__ == "__main__":
    main()
