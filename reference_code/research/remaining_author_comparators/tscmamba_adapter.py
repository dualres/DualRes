"""Leakage-safe adapter around the pinned original TSCMamba classifier.

Only source support windows may fit the CWT scaling extrema.  The author model
and its CWT/resize construction are imported unchanged from the pinned release.
"""
from __future__ import annotations
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
UPSTREAM = ROOT / 'external' / 'supervised_classifiers' / 'TSCMamba_original'
DEPS = HERE / 'deps_tscmamba'

def _imports():
    for path in (str(DEPS), str(UPSTREAM)):
        if path not in sys.path:
            sys.path.insert(0, path)
    import pywt
    from skimage.transform import resize
    from models.TSCMamba import Model
    return (pywt, resize, Model)

class SourceCWT:
    """Exact author CWT/resize operation with source-only min/max scaling."""

    def __init__(self, scales: int=64, size: int=64, wavelet: str='morl'):
        (self.scales, self.size, self.wavelet) = (scales, size, wavelet)
        self.lo: float | None = None
        self.hi: float | None = None

    def _raw(self, x: np.ndarray) -> np.ndarray:
        (pywt, resize, _) = _imports()
        assert x.ndim == 2 and x.shape[1] == 32768 and np.isfinite(x).all()
        out = np.empty((len(x), 1, self.size, self.size), dtype=np.float32)
        for (i, series) in enumerate(x):
            (coeffs, _) = pywt.cwt(series, self.scales, self.wavelet)
            out[i, 0] = resize(coeffs, (self.size, self.size), mode='constant')
        assert np.isfinite(out).all()
        return out

    def fit(self, source: np.ndarray) -> 'SourceCWT':
        raw = self._raw(source)
        (self.lo, self.hi) = (float(raw.min()), float(raw.max()))
        assert np.isfinite(self.lo) and self.hi > self.lo
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        assert self.lo is not None and self.hi is not None
        raw = self._raw(x)
        result = (raw - self.lo) / (self.hi - self.lo)
        assert np.isfinite(result).all()
        return result.astype(np.float32, copy=False)

class TSCMamba(nn.Module):
    """Author Model with the released classification-script configuration."""

    def __init__(self, classes: int):
        super().__init__()
        (_, _, Model) = _imports()
        config = dict(task_name='classification', enc_in=1, seq_len=32768, projected_space=64, rescale_size=64, patch_size=8, dropout=0.2, dconv=4, d_state=128, e_fact=2, num_mambas=1, no_rocket=1, half_rocket=0, additive_fusion=1, max_pooling=1, initial_focus=1.0, only_forward_scan=0, reverse_flip=0, flip_dir=2, num_class=classes)
        self.config = config
        self.net = Model(SimpleNamespace(**config))

    def forward(self, cwt: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
        assert cwt.ndim == 4 and cwt.shape[1:] == (1, 64, 64)
        assert raw.ndim == 2 and raw.shape[1] == 32768
        return self.net(cwt, raw.unsqueeze(1))

    @property
    def active_parameters(self) -> int:
        return sum((p.numel() for p in self.parameters() if p.requires_grad))
