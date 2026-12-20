import sys
from contextlib import contextmanager
from pathlib import Path
import torch
from torch import nn
from research.supervised_classification import candidate as sc
from research.supervised_classification.models import Classifier as ReleasedClassifier
from research.mamba_long_context.core import seed_all
ROOT = Path(__file__).resolve().parents[2]
NEURAL = ('dualres', 'mambasl', 'moderntcn', 'medformer')
ALL = NEURAL + ('minirocket',)

@contextmanager
def constructor_seeds(seed):
    """Honor wrapper seed despite legacy encoder/head defaults of 41/1041."""
    original = sc.seed_all

    def mapped(value):
        return original(seed if value == 41 else seed + 1000 if value == 1041 else value)
    sc.seed_all = mapped
    try:
        yield
    finally:
        sc.seed_all = original

class DualResClassifier(nn.Module):

    def __init__(self, classes, device, seed):
        super().__init__()
        seed_all(seed)
        sc.DEV = device
        from research.stft_dualres_ossm import model as dm
        dm.c.DEV = device
        with constructor_seeds(seed):
            self.net = dm.model(classes).to(device)
        self.config = {'architecture': 'DualRes-STFT-OSSM', 'seed': seed, 'head_seed': seed + 1000}

    def forward(self, x):
        return self.net(x)

    def loss(self, z, y):
        return nn.functional.cross_entropy(z, y)

    def scores(self, z):
        return z.softmax(-1)

    def encoder_parameters(self):
        return sum((p.numel() for (n, p) in self.net.named_parameters() if not n.startswith('head.')))

class WrappedReleased(nn.Module):

    def __init__(self, method, classes, device, seed):
        super().__init__()
        sc.DEV = device
        mapped = method
        self.inner = ReleasedClassifier(mapped, classes, device, seed)
        self.method = method
        self.config = self.inner.config

    def forward(self, x):
        return self.inner(x)

    def loss(self, z, y):
        return self.inner.loss(z, y)

    def scores(self, z):
        return self.inner.scores(z)

    def encoder_parameters(self):
        prefixes = {'mambasl': 'net.out_layer.', 'medformer': 'net.projection.', 'moderntcn': 'net.model.head_class.'}
        return sum((p.numel() for (n, p) in self.inner.named_parameters() if not n.startswith('inner.' + prefixes[self.method])))

def build(method, classes, device='cuda:1', seed=41):
    if method == 'dualres':
        return DualResClassifier(classes, device, seed)
    return WrappedReleased(method, classes, device, seed)
