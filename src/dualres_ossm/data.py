"""Prepared recordings and explicit sample-index manifests; no random split."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from scipy.signal import resample_poly
from fractions import Fraction
from .model import WINDOW, SAMPLE_RATE


def resample_recording(x, native_rate):
    """Basic polyphase resampling; acquisition rate must be known, not guessed."""
    native_rate = float(native_rate)
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 1 or not np.isfinite(a).all() or not np.isfinite(native_rate) or native_rate <= 0:
        raise ValueError("Need a finite mono recording and positive sampling rate")
    ratio = Fraction(SAMPLE_RATE / native_rate).limit_denominator(100000)
    return resample_poly(a, ratio.numerator, ratio.denominator).astype(np.float32)


def normalize(x):
    x = x - x.mean(-1, keepdim=True)
    return x / x.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-10)


def load_manifest(path):
    obj = json.loads(Path(path).read_text())
    if obj['sample_rate'] != SAMPLE_RATE or obj['window_samples'] != WINDOW:
        raise ValueError("This release requires 64 kHz, 32768-sample prepared windows")
    records = obj['records']
    for split in obj['folds'].values():
        source = {r['record_id'] for r in split['support']}
        target = {r['record_id'] for r in split['evaluation']}
        if source & target:
            raise ValueError("Recording overlap between support and evaluation")
        if not (source | target) <= records.keys():
            raise ValueError("Split refers to an unknown recording")
        labels = {records[r]['label'] for r in source}
        if labels != set(range(obj['num_classes'])):
            raise ValueError("Support must cover every class")
        entries = list(split['support'])
        for name in ('evaluation', 'validation', 'within', 'cross'):
            selected = split.get(name, [])
            ids = {entry['record_id'] for entry in selected}
            if ids & source or not ids <= records.keys():
                raise ValueError(f'Invalid recording roles in {name}')
            entries.extend(selected)
        for entry in entries:
            if not entry['starts'] or min(entry['starts']) < 0 or len(set(entry['starts'])) != len(entry['starts']):
                raise ValueError("Invalid/duplicate window start")
    return obj


def windows(root, manifest, entry, device, *, normalize_input=True):
    record = manifest['records'][entry['record_id']]
    root = Path(root).resolve()
    path = (root / record['file']).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Recording path escapes the supplied data root")
    a = np.load(path, mmap_mode='r', allow_pickle=False)
    if a.ndim != 1 or any(t + WINDOW > len(a) for t in entry['starts']):
        raise ValueError(f"Wrong shape or insufficient samples: {entry['record_id']}")
    x = np.stack([a[t:t+WINDOW] for t in entry['starts']]).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite input")
    if not normalize_input:
        return torch.as_tensor(x, device=device)
    if manifest.get('normalization_backend') == 'numpy':
        x = x - x.mean(-1, keepdims=True)
        x = x / np.maximum(np.sqrt(np.mean(x*x, axis=-1, keepdims=True)), 1e-10)
        return torch.as_tensor(x, device=device)
    return normalize(torch.as_tensor(x, device=device))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
