"""The fixed 64-channel DualRes-OSSM, without research-workspace imports.

CUDA uses the official mamba_ssm real selective-scan kernel. The explicitly
requested reference backend is a slow differentiable complex recurrence for
verification; it is never selected silently as a CUDA fallback.
"""
import math
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SAMPLE_RATE = 64000
WINDOW = 32768
HOP = 128
TOKEN_RATE = SAMPLE_RATE / HOP
WIDTH = 64
OSCILLATORS = 8


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class DualResOSSM(nn.Module):
    """Input: normalized float32 (batch, 32768). Output: class logits.

    Parameter count: 39,528 + 65 * num_classes. Construct on CPU, then use .to().
    Seeded initialization preserves the original research initialization order.
    This intentionally sets global RNGs; the training recipe resets per fit.
    """
    def __init__(self, num_classes, *, seed=41, backend="cuda", jitter=0.10):
        super().__init__()
        if num_classes < 2 or backend not in ("cuda", "reference"):
            raise ValueError("Need at least two classes and backend cuda/reference")
        if jitter < 0:
            raise ValueError("jitter must be nonnegative")
        self.num_classes, self.seed = num_classes, seed
        self.backend, self.sigma = backend, jitter
        seed_all(seed)
        # Preserve RNG draws of two deleted historical stem layers. These are
        # NOT registered, evaluated, trained, or part of the released architecture.
        # Removing these draws would change all subsequent seed-41 core weights.
        nn.Conv1d(1, WIDTH, 15, padding=7, padding_mode="circular", bias=False)
        nn.Linear(WIDTH, WIDTH)
        self.norm = nn.LayerNorm(WIDTH)
        self.u = nn.Linear(WIDTH, WIDTH)
        self.gamma = nn.Linear(WIDTH, WIDTH)
        nn.init.zeros_(self.gamma.weight)
        nn.init.zeros_(self.gamma.bias)
        rates = np.log(2) * SAMPLE_RATE / torch.logspace(np.log10(64), np.log10(4096), WIDTH)
        self.log_gamma = nn.Parameter(rates.log())
        frequencies = torch.logspace(np.log10(10), np.log10(200), OSCILLATORS)
        self.freq_logits = nn.Parameter(torch.logit(frequencies / (TOKEN_RATE / 2)))
        self.b = nn.Linear(WIDTH, 2 * OSCILLATORS)
        self.c = nn.Linear(WIDTH, 2 * OSCILLATORS)
        self.mix = nn.Linear(WIDTH, WIDTH)
        self.gate = nn.Linear(WIDTH, WIDTH)
        seed_all(seed + 1000)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(WIDTH, num_classes))
        rng = torch.get_rng_state()
        self.short_input = nn.Linear(129, 32)
        self.long_input = nn.Linear(513, 32)
        self.register_buffer("hann256", torch.hann_window(256, periodic=True))
        self.register_buffer("hann1024", torch.hann_window(1024, periodic=True))
        torch.set_rng_state(rng)

    def spectral_tokens(self, x):
        if x.ndim != 2 or x.shape[-1] != WINDOW:
            raise ValueError(f"Expected (batch, {WINDOW}), got {tuple(x.shape)}")
        def spectrum(n, window):
            return torch.stft(x, n_fft=n, hop_length=HOP, win_length=n,
                              window=window, center=False, normalized=False,
                              onesided=True, return_complex=True).abs().log1p().transpose(1, 2)
        return spectrum(256, self.hann256)[:, 3:252], spectrum(1024, self.hann1024)

    def features(self, x):
        short, long = self.spectral_tokens(x)
        return torch.cat((self.short_input(short), self.long_input(long)), dim=-1)

    def coefficients(self, e):
        delta = torch.exp(self.log_gamma + self.gamma(e).tanh()) / TOKEN_RATE
        if self.training and self.sigma:
            noise = torch.randn((len(e), 1, e.shape[-1]), device=e.device, dtype=e.dtype) * self.sigma
            delta = delta * torch.exp(noise - 0.5 * self.sigma**2)
        omega = 2 * np.pi * (TOKEN_RATE / 2) * self.freq_logits.sigmoid()
        b = self.b(e).tanh().reshape(*e.shape[:2], OSCILLATORS, 2)
        c = self.c(e).tanh().reshape(*e.shape[:2], OSCILLATORS, 2) / np.sqrt(OSCILLATORS)
        return self.u(e), delta, omega, b, c

    @staticmethod
    def reference_scan(u, delta, omega, b, c):
        h = torch.zeros(u.shape[0], u.shape[2], OSCILLATORS, device=u.device,
                        dtype=torch.complex128 if u.dtype == torch.float64 else torch.complex64)
        outputs = []
        for t in range(u.shape[1]):
            bt, ct = torch.view_as_complex(b[:, t].contiguous()), torch.view_as_complex(c[:, t].contiguous())
            rotation = torch.complex(-delta[:, t, :, None], -omega[None, None, :] / TOKEN_RATE)
            h = rotation.exp() * h + (-torch.expm1(-delta[:, t, :, None])) * bt[:, None, :] * u[:, t, :, None]
            outputs.append((ct.conj()[:, None, :] * h).real.sum(-1))
        return torch.stack(outputs, dim=1)

    @staticmethod
    def cuda_scan(u, delta, omega, b, c):
        if not u.is_cuda:
            raise RuntimeError("Official CUDA scan needs CUDA. Use backend='reference' explicitly for CPU verification.")
        try:
            from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
        except ImportError as exc:
            raise RuntimeError("Install the official mamba-ssm package in Linux/WSL with compatible PyTorch/CUDA.") from exc
        phase = torch.arange(1, u.shape[1] + 1, device=u.device, dtype=u.dtype)[:, None] * omega[None, :] / TOKEN_RATE
        co, si = phase.cos()[None], phase.sin()[None]
        def rotate(v):
            q = torch.stack((v[..., 0]*co-v[..., 1]*si, v[..., 0]*si+v[..., 1]*co), -1)
            return q.flatten(-2).transpose(1, 2).contiguous()
        inp = (u * (-torch.expm1(-delta)) / delta).transpose(1, 2).contiguous()
        a = -torch.ones(u.shape[-1], 2*OSCILLATORS, device=u.device, dtype=u.dtype)
        return selective_scan_fn(inp, delta.transpose(1, 2).contiguous(), a,
                                 rotate(b), rotate(c), delta_softplus=False).transpose(1, 2)

    def forward(self, x):
        e = self.features(x)
        scan = self.cuda_scan if self.backend == "cuda" else self.reference_scan
        y = scan(*self.coefficients(self.norm(e)))
        out = e + self.mix(y) * F.silu(self.gate(y))
        return self.head(out.mean(1))
