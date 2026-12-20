"""Released supervised classifier implementations; native raw-sample input."""
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from research.author_protocol_comparison import candidate
ROOT = Path(__file__).resolve().parents[2]
AUTHORS = ROOT / 'external/supervised_classifiers'
MAMBASL_COMPAT = Path(__file__).resolve().parent / 'mambasl_compat'

def author(name, module):
    root = AUTHORS / name
    if name == 'ModernTCN':
        root = root / 'ModernTCN-classification'
    for key in list(sys.modules):
        if key.split('.')[0] in ('models', 'layers', 'utils'):
            del sys.modules[key]
    if name == 'MambaSL':
        sys.path.insert(0, str(MAMBASL_COMPAT))
    sys.path.insert(0, str(ROOT / 'research/supervised_classification/deps'))
    sys.path.insert(0, str(root))
    return importlib.import_module(module)

class Classifier(nn.Module):

    def __init__(self, method, classes, device='cuda:1', seed=41):
        super().__init__()
        self.method = method
        candidate.seed_all(seed)
        c = dict(task_name='classification', seq_len=32768, label_len=0, pred_len=0, enc_in=1, c_out=1, num_class=classes, embed='fixed', freq='h', dropout=0.1, output_attention=False, activation='gelu')
        if method == 'mambasl':
            mod = author('MambaSL', 'models.MambaSingleLayer')
            c.update(d_model=32, d_ff=1, expand=1, d_conv=4, tv_dt=1, tv_B=1, tv_C=0, use_D=0, num_kernels=360, n_heads=8, use_revin=False, save_csv=False, mamba_projection_type='gating', device=device)
            self.net = mod.Model(SimpleNamespace(**c))
        elif method == 'patchtst':
            mod = author('MambaSL', 'models.PatchTST')
            c.update(e_layers=2, d_model=32, d_ff=128, n_heads=4, factor=1, patch_size=2048, patch_stride=1024)
            self.net = mod.Model(SimpleNamespace(**c))
        elif method == 'itransformer':
            mod = author('MambaSL', 'models.iTransformer')
            c.update(e_layers=2, d_model=32, d_ff=64, n_heads=4, factor=1)
            self.net = mod.Model(SimpleNamespace(**c))
        elif method == 'crossformer':
            mod = author('MambaSL', 'models.Crossformer')
            c.update(e_layers=1, d_model=32, d_ff=64, n_heads=4, factor=3, seg_len_cf=1024)
            self.net = mod.Model(SimpleNamespace(**c))
        elif method == 'dualres_ossm':
            mod = importlib.import_module('research.stft_dualres_ossm.model')
            self.net = mod.model(classes)
            self.config = dict(frozen_model='research.stft_dualres_ossm.model.DualSTFTOssm', short_fft=256, long_fft=1024, hop=128, jitter=0.1)
        elif method == 'medformer':
            mod = author('Medformer', 'models.Medformer')
            c.update(d_model=128, d_ff=256, n_heads=8, e_layers=6, single_channel=False, patch_len_list='128,256,512', augmentations='none,drop0.25', no_inter_attn=False)
            self.net = mod.Model(SimpleNamespace(**c))
        elif method == 'moderntcn':
            mod = author('ModernTCN', 'models.ModernTCN')
            c.update(stem_ratio=6, downsample_ratio=2, ffn_ratio=1, num_blocks=[1, 1, 1], large_size=[9, 9, 9], small_size=[5, 5, 5], dims=[32, 64, 128], dw_dims=[32, 64, 128], small_kernel_merged=False, head_dropout=0.0, use_multi_scale=False, revin=1, affine=0, subtract_last=0, individual=0, kernel_size=25, patch_size=32, patch_stride=16, class_dropout=0.1, decomposition=0, dropout=0.5)
            self.net = mod.Model(SimpleNamespace(**c))
        else:
            raise ValueError(method)
        self.config = c
        self.to(device)

    def forward(self, x):
        signal = x.unsqueeze(-1)
        if self.method == 'dualres_ossm':
            return self.net(x)
        mask = torch.ones(x.shape, device=x.device, dtype=x.dtype)
        return self.net(signal, mask, None, None)

    def loss(self, logits, y):
        return nn.functional.cross_entropy(logits, y)

    def scores(self, logits):
        return logits.softmax(-1)
