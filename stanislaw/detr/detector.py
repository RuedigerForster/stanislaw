"""DETR peak detector — thin wrapper around the QuanFormer checkpoint.

Loads checkpoint0029.pth once; exposes detect(rt, signal) → list of RT boundaries.
Keeps PyTorch isolated to this module so the rest of the pipeline is pure JAX.
"""

from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from .render import render_roi, bbox_to_rt

QUANFORMER_ROOT = Path("/home/nvidiauser/Desktop/Integration/QuanFormer")
CHECKPOINT = QUANFORMER_ROOT / "resources" / "checkpoint0029.pth"

_TRANSFORM = T.Compose([
    T.Resize(800),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def _load_model(checkpoint: Path = CHECKPOINT) -> torch.nn.Module:
    if str(QUANFORMER_ROOT) not in sys.path:
        sys.path.insert(0, str(QUANFORMER_ROOT))
    from quanformer.hubconf import detr_resnet50
    model = detr_resnet50(pretrained=False, num_classes=1)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    model.eval()
    return model


class DETRDetector:
    def __init__(self, confidence: float = 0.5, half_min: float = 1.5):
        self.confidence = confidence
        self.half_min = half_min
        self._model: torch.nn.Module | None = None

    def _get_model(self) -> torch.nn.Module:
        if self._model is None:
            self._model = _load_model()
        return self._model

    def detect(
        self,
        rt: np.ndarray,
        signal: np.ndarray,
        center_rt: float,
    ) -> list[tuple[float, float, float]]:
        """
        Run DETR on the ROI around center_rt.

        Returns list of (rt_left, rt_right, confidence) sorted by rt_left.
        Empty list if no peaks detected above threshold.
        """
        img, xlim = render_roi(rt, signal, center_rt, self.half_min)
        tensor = _TRANSFORM(img).unsqueeze(0)  # (1, 3, H, W)

        model = self._get_model()
        with torch.no_grad():
            outputs = model(tensor)

        # outputs["pred_logits"]: (1, num_queries, num_classes+1)
        # outputs["pred_boxes"]:  (1, num_queries, 4) — [cx, cy, w, h] ∈ [0,1]
        logits = outputs["pred_logits"][0]          # (num_queries, 2)
        boxes  = outputs["pred_boxes"][0]           # (num_queries, 4)

        probs = logits.softmax(-1)[:, :-1]          # drop no-object class
        scores = probs.max(-1).values               # (num_queries,)

        results = []
        for score, box in zip(scores.tolist(), boxes.tolist()):
            if score >= self.confidence:
                cx, cy, w, h = box
                rt_l, rt_r = bbox_to_rt(cx, cy, w, h, xlim)
                results.append((rt_l, rt_r, score))

        results.sort(key=lambda x: x[0])
        return results
