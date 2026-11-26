"""Mesure le temps d'inférence selon la variante et la taille d'entrée.

À lancer sur le Raspberry Pi 5 pour choisir model.variant / model.input_size :
    python scripts/benchmark.py chemin/vers/image.jpg
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.depth_model import DepthEstimator, download_model  # noqa: E402

img = cv2.imread(sys.argv[1])
for variant in ("int8", "fp16", "fp32"):
    path = download_model("models", variant)
    for size in (308, 392, 518):
        try:
            est = DepthEstimator(path, size)
        except Exception as e:  # noqa: BLE001 — certaines variantes peuvent manquer d'opérateurs
            print(f"{variant:5s} {size}: indisponible ({e})")
            continue
        est.predict(img)  # préchauffage
        t0 = time.perf_counter()
        for _ in range(3):
            est.predict(img)
        print(f"{variant:5s} {size}: {(time.perf_counter() - t0) / 3:.2f} s/image (total, avec pré/post-traitement)")
