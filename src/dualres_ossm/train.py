"""Terminal supervised fitting; train every fold before any target evaluation."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .model import DualResOSSM
from .data import load_manifest, windows, sha256


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True)
    p.add_argument('--data-root', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--seed', type=int, default=41)
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()
    if not a.device.startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError("Training uses the official CUDA backend; no silent CPU substitution")
    torch.cuda.set_device(a.device)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    spec = load_manifest(a.manifest)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    if any((out/fold/'model.pt').exists() for fold in spec['folds']):
        raise FileExistsError("Refusing to overwrite completed fits; choose a new output folder")
    recipe = spec['training']
    provenance = {'manifest_sha256': sha256(a.manifest), 'seed': a.seed,
                  'device': a.device, 'training': recipe, 'model': 'DualResOSSM',
                  'torch': torch.__version__, 'selection': 'terminal', 'pretraining': False}
    (out/'provenance.json').write_text(json.dumps(provenance, indent=2))
    for fold, split in spec['folds'].items():
        dest = out/fold
        dest.mkdir(exist_ok=True)
        xx = [windows(a.data_root, spec, item, a.device) for item in split['support']]
        x = torch.cat(xx)
        y = torch.tensor([spec['records'][item['record_id']]['label'] for item in split['support']
                          for _ in item['starts']], device=a.device)
        model = DualResOSSM(spec['num_classes'], seed=a.seed).to(a.device)
        opt = torch.optim.Adam(model.parameters(), lr=recipe['learning_rate'])
        schedule = torch.optim.lr_scheduler.ExponentialLR(opt, recipe['decay'])
        rng = np.random.default_rng(a.seed+1000)
        history = []
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); start = time.perf_counter()
        for step in range(1, recipe['updates']+1):
            model.train(); order = rng.permutation(len(y)); opt.zero_grad(set_to_none=True)
            losses = []
            for j in range(0, len(y), recipe['microbatch']):
                ix = order[j:j+recipe['microbatch']]
                loss = F.cross_entropy(model(x[ix]), y[ix])*len(ix)/len(y)
                loss.backward(); losses.append(loss.detach())
            value = torch.stack(losses).double().sum()
            if not torch.isfinite(value) or not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError("Invalid loss/gradient; fit stopped")
            opt.step(); schedule.step()
            history.append({'step': step, 'loss': value.item(), 'lr': opt.param_groups[0]['lr']})
            if step % 25 == 0: print(f'{fold} step={step} loss={value.item():.6f}', flush=True)
        torch.cuda.synchronize()
        fit = {'training_seconds': time.perf_counter()-start,
               'parameters': sum(p.numel() for p in model.parameters()),
               'peak_training_allocated_mib': torch.cuda.max_memory_allocated()/2**20}
        torch.save({'model': model.state_dict(), 'num_classes': spec['num_classes'],
                    'seed': a.seed, 'manifest_sha256': provenance['manifest_sha256']}, dest/'model.pt')
        fit['serialized_bytes'] = (dest/'model.pt').stat().st_size
        (dest/'history.json').write_text(json.dumps(history, indent=2))
        (dest/'training.json').write_text(json.dumps(fit, indent=2))
    print('All source fits complete. Run dualres-evaluate separately.')

if __name__ == '__main__': main()
