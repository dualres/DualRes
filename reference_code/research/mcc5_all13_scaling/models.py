from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from research.nonbearing_campaign.models import build as build_nonbearing
from research.author_protocol_comparison.models import Classifier as AuthorClassifier, author
from research.author_protocol_comparison import candidate
NEURAL = ('dualres', 'mambasl', 'moderntcn', 'patchtst', 'itransformer', 'crossformer', 'medformer')

class Standard(nn.Module):

    def __init__(self, method, classes, device, seed):
        super().__init__()
        self.method = method
        if method == 'dualres':
            self.inner = build_nonbearing('dualres', classes, device, seed)
        else:
            self.inner = AuthorClassifier(method, classes, device, seed)
        self.config = getattr(self.inner, 'config', {'method': method})

    def forward(self, x):
        return self.inner(x)

    def loss(self, z, y):
        return self.inner.loss(z, y)

    def scores(self, z):
        return self.inner.scores(z)

def build(method, classes=8, device='cuda:0', seed=41):
    assert method in NEURAL
    return Standard(method, classes, device, seed).to(device)
