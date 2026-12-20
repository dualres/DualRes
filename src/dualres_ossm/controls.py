"""Same-frontend Mamba and the four registered component controls."""
import numpy as np
import torch
from torch import nn
from .model import DualResOSSM, TOKEN_RATE, OSCILLATORS as K, seed_all

CONTROLS=('short_only','long_only','no_rotation','no_jitter')

class AblationOSSM(DualResOSSM):
    def __init__(self,classes,control,seed=41,backend="cuda"):
        super().__init__(classes,seed=seed,backend=backend)
        assert control in CONTROLS
        self.control=control
        if control=='short_only':self.long_input.requires_grad_(False)
        if control=='long_only':self.short_input.requires_grad_(False)
        if control=='no_rotation':self.freq_logits.requires_grad_(False)

    def features(self,x):
        short,long=self.spectral_tokens(x)
        a,b=self.short_input(short),self.long_input(long)
        if self.control=='short_only':b=torch.zeros_like(b)
        if self.control=='long_only':a=torch.zeros_like(a)
        return torch.cat((a,b),-1)

    def coefficients(self,e):
        if self.control=='no_jitter':
            delta=torch.exp(self.log_gamma+self.gamma(e).tanh())/TOKEN_RATE
            if self.training:
                # Match full-model RNG consumption, without perturbing damping.
                torch.randn((len(e),1,e.shape[-1]),device=e.device,dtype=e.dtype)
            omega=2*np.pi*(TOKEN_RATE/2)*self.freq_logits.sigmoid()
            b=self.b(e).tanh().reshape(*e.shape[:2],K,2)
            cc=self.c(e).tanh().reshape(*e.shape[:2],K,2)/np.sqrt(K)
            return self.u(e),delta,omega,b,cc
        u,delta,omega,b,cc=super().coefficients(e)
        if self.control=='no_rotation':omega=torch.zeros_like(omega)
        return u,delta,omega,b,cc

class DualTokens(nn.Module):
    """The selected model's exactly aligned dual-resolution frontend only."""
    def __init__(self):
        super().__init__()
        self.short_input = nn.Linear(129, 32)
        self.long_input = nn.Linear(513, 32)
        self.register_buffer('hann256', torch.hann_window(256, periodic=True))
        self.register_buffer('hann1024', torch.hann_window(1024, periodic=True))

    def forward(self, x):
        short = torch.stft(
            x, n_fft=256, hop_length=128, win_length=256, window=self.hann256,
            center=False, normalized=False, onesided=True, return_complex=True,
        ).abs().log1p().transpose(1, 2)[:, 3:252]
        long = torch.stft(
            x, n_fft=1024, hop_length=128, win_length=1024, window=self.hann1024,
            center=False, normalized=False, onesided=True, return_complex=True,
        ).abs().log1p().transpose(1, 2)
        return torch.cat((self.short_input(short), self.long_input(long)), dim=-1)

class DualMamba(nn.Module):
    """One official Mamba-1 residual over the aligned dual-resolution tokens."""
    def __init__(self, classes, seed=41):
        super().__init__()
        from mamba_ssm import Mamba
        seed_all(seed)
        self.front = DualTokens()
        self.norm = nn.LayerNorm(64)
        self.mixer = Mamba(64, d_state=16, d_conv=4, expand=2)
        self.head = nn.Sequential(nn.Dropout(.1), nn.Linear(64, classes))

    def forward(self, x):
        z = self.front(x)
        return self.head((z + self.mixer(self.norm(z))).mean(1))
