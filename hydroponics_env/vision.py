"""Top-down camera: segmentation + CV inference produce per-crop indices.

The camera captures at fixed intervals when there is enough light to segment;
between captures the last readings are held. CV estimates carry random error
per capture and a per-cycle multiplicative bias (lighting, lens, model drift);
tipburn below the detection limit reads as zero.
"""
from __future__ import annotations

from . import crop


def true_indices(c, X_sdw: float, health: float, greenness: float, tipburn: float = 0.0) -> dict:
    return {"pixel_area": crop.canopy_cover(c, X_sdw), "greenness": greenness,
            "health_index": health, "tipburn_index": tipburn}


class Camera:
    KEYS = ("pixel_area", "greenness", "health_index", "tipburn_index")

    def __init__(self, sensor_cfg):
        self.cfg = sensor_cfg
        self.readings = None
        self.last_capture_h = -1e9
        self.bias = {k: 1.0 for k in self.KEYS}
        self.dropout = False

    def reset(self, t_h, truth, rng):
        b = self.cfg.camera_bias_rel
        self.bias = {k: 1.0 + rng.uniform(-b, b) for k in self.KEYS}
        self.readings = self._noisy(truth, rng)
        self.last_capture_h = t_h

    def update(self, t_h: float, par: float, truth: dict, rng) -> bool:
        """Capture if the interval has passed and it's light enough. Returns True on capture."""
        due = t_h - self.last_capture_h >= self.cfg.camera_interval_h - 1e-9
        if due and par >= self.cfg.camera_min_par_W_m2 and not self.dropout:
            self.readings = self._noisy(truth, rng)
            self.last_capture_h = t_h
            return True
        return False

    def staleness_h(self, t_h: float) -> float:
        return t_h - self.last_capture_h

    def _noisy(self, truth, rng):
        sd = self.cfg.noise_std
        out = {}
        for k in self.KEYS:
            v = truth[k]
            if k == "tipburn_index" and v < self.cfg.tipburn_detect_min:
                v = 0.0
            out[k] = min(max(v * self.bias[k] + rng.normal(0.0, sd[k]), 0.0), 1.0)
        return out
