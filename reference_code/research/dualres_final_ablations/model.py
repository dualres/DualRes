import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from research.stft_dualres_ossm.model import DualSTFTOssm
from research.patch_ossm_pilot.model import TOKEN_RATE
from research.ossm_pilot.run import K
from research.supervised_classification import candidate as c
from research.nonbearing_campaign.models import constructor_seeds
CONTROLS = ('short_only', 'long_only', 'no_rotation', 'no_jitter')

class AblationOSSM(DualSTFTOssm):

    def __init__(self, classes, control):
        super().__init__(classes)
        assert control in CONTROLS
        self.control = control
        if control == 'short_only':
            self.long_input.requires_grad_(False)
        if control == 'long_only':
            self.short_input.requires_grad_(False)
        if control == 'no_rotation':
            self.freq_logits.requires_grad_(False)

    def features(self, x):
        (short, long) = self.spectral_tokens(x)
        (a, b) = (self.short_input(short), self.long_input(long))
        if self.control == 'short_only':
            b = torch.zeros_like(b)
        if self.control == 'long_only':
            a = torch.zeros_like(a)
        return torch.cat((a, b), -1)

    def coefficients(self, e):
        if self.control == 'no_jitter':
            delta = torch.exp(self.log_gamma + self.gamma(e).tanh()) / TOKEN_RATE
            if self.training:
                torch.randn((len(e), 1, e.shape[-1]), device=e.device, dtype=e.dtype)
            omega = 2 * np.pi * (TOKEN_RATE / 2) * self.freq_logits.sigmoid()
            b = self.b(e).tanh().reshape(*e.shape[:2], K, 2)
            cc = self.c(e).tanh().reshape(*e.shape[:2], K, 2) / np.sqrt(K)
            return (self.u(e), delta, omega, b, cc)
        (u, delta, omega, b, cc) = super().coefficients(e)
        if self.control == 'no_rotation':
            omega = torch.zeros_like(omega)
        return (u, delta, omega, b, cc)

class Classifier(nn.Module):

    def __init__(self, control, classes, device, seed=41):
        super().__init__()
        c.DEV = device
        c.seed_all(seed)
        with constructor_seeds(seed):
            self.net = AblationOSSM(classes, control).to(device)

    def forward(self, x):
        return self.net(x)

    def loss(self, z, y):
        return F.cross_entropy(z, y)

    def scores(self, z):
        return z.softmax(-1)
