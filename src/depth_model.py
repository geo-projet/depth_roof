"""Estimation de profondeur monoculaire avec Depth Anything V2 Small (ONNX).

Le modèle (~25 M paramètres) tourne sur CPU via onnxruntime, y compris sur
Raspberry Pi 5 (ARM64). La sortie est une *disparité relative* (valeurs
grandes = proche), définie à une transformation affine près.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

HF_REPO = "onnx-community/depth-anything-v2-small"
VARIANTS = {
    "fp32": "onnx/model.onnx",          # ~99 Mo, référence
    "fp16": "onnx/model_fp16.onnx",     # ~50 Mo
    "int8": "onnx/model_quantized.onnx",  # ~27 Mo, recommandé sur Pi 5
}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def download_model(model_dir: str | Path, variant: str = "fp32") -> Path:
    """Télécharge le modèle ONNX depuis Hugging Face (une seule fois)."""
    from huggingface_hub import hf_hub_download

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    local = model_dir / f"depth_anything_v2_small_{variant}.onnx"
    if local.exists():
        return local
    tmp = hf_hub_download(HF_REPO, VARIANTS[variant], local_dir=model_dir / "_hf")
    Path(tmp).replace(local)
    return local


class DepthEstimator:
    def __init__(self, model_path: str | Path, input_size: int = 518,
                 threads: int | None = None, use_gpu: bool = False):
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        providers = ["CPUExecutionProvider"]
        if use_gpu and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        self.session = ort.InferenceSession(str(model_path), so, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        # Le côté court est redimensionné à input_size, arrondi au multiple de 14.
        self.input_size = int(round(input_size / 14) * 14)
        self.last_inference_s = 0.0

    def _preprocess(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        scale = self.input_size / min(h, w)
        nh = max(14, int(round(h * scale / 14)) * 14)
        nw = max(14, int(round(w * scale / 14)) * 14)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_CUBIC)
        x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
        return x.transpose(2, 0, 1)[None]

    def predict(self, bgr: np.ndarray) -> np.ndarray:
        """Retourne la disparité relative (float32) à la résolution de l'image."""
        h, w = bgr.shape[:2]
        x = self._preprocess(bgr)
        t0 = time.perf_counter()
        out = self.session.run(None, {self.input_name: x})[0]
        self.last_inference_s = time.perf_counter() - t0
        disp = np.squeeze(out).astype(np.float32)
        return cv2.resize(disp, (w, h), interpolation=cv2.INTER_LINEAR)


def colorize(disp: np.ndarray) -> np.ndarray:
    d = disp - np.nanpercentile(disp, 1)
    d = np.clip(d / max(np.nanpercentile(d, 99), 1e-6), 0, 1)
    return cv2.applyColorMap((d * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
