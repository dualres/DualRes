import argparse, gc, time
import numpy as np
import torch
from . import common as c
from .tscmamba_compat import SourceCWT, TSCMamba

def verify_plan():
    p = c.read(c.B / 'PLAN.json')
    for (path, want) in p['hashes'].items():
        assert c.digest(c.ROOT / path) == want, path
    return p

def run(gpu):
    verify_plan()
    device = f'cuda:{gpu}'
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    spec = c.roles()
    c.audit_roles(spec)
    out = c.B / 'runs' / 'tscmamba' / 'seed41'
    if (out / 'RESULTS.json').exists():
        assert c.read(out / 'RESULTS.json')['status'] == 'complete'
        return
    c.write(out / 'ROLES.json', spec)
    started_all = time.perf_counter()
    for fold in c.FOLDS:
        for n in c.LEVELS:
            dest = out / f'records{n}' / fold
            if (dest / 'TRAIN.json').exists():
                continue
            assert not dest.exists()
            dest.mkdir(parents=True)
            ids = spec['splits'][fold]['source_by_level'][str(n)]
            raw = c.data.normalize(c.raw_windows(spec, ids, 12))
            front = SourceCWT()
            raw_cwt = front._raw(raw)
            front.lo = float(raw_cwt.min())
            front.hi = float(raw_cwt.max())
            assert front.hi > front.lo
            z_np = ((raw_cwt - front.lo) / (front.hi - front.lo)).astype(np.float32)
            x = torch.as_tensor(raw, device=device)
            z = torch.as_tensor(z_np, device=device)
            y = torch.arange(c.CLASSES, device=device).repeat_interleave(12 * n)
            torch.manual_seed(c.SEED)
            np.random.seed(c.SEED)
            model = TSCMamba(c.CLASSES).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=0.0005)
            sched = torch.optim.lr_scheduler.ExponentialLR(opt, 0.99)
            rng = np.random.default_rng(1041)
            hist = []
            active = None
            c.write(dest / 'PROVENANCE.json', {'method': 'tscmamba', 'fold': fold, 'records_per_class': n, 'windows_per_record': 12, 'support_ids': [spec['records'][i]['id'] for i in ids], 'epochs': 300, 'seed': 41, 'source_only_cwt_scaling': True, 'cwt': {'scales': 64, 'size': 64, 'wavelet': 'morl'}, 'config': model.config, 'protocol_hash': c.digest(c.B / 'PROTOCOL.md'), 'review_hash': c.digest(c.B / 'MATH_REVIEW.md')})
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.perf_counter()
            for epoch in range(1, 301):
                model.train()
                order = rng.permutation(len(y))
                opt.zero_grad(set_to_none=True)
                total = 0.0
                for j in range(0, len(y), 4):
                    ix = order[j:j + 4]
                    logits = model(z[ix], x[ix])
                    assert logits.shape == (len(ix), c.CLASSES) and torch.isfinite(logits).all()
                    loss = torch.nn.functional.cross_entropy(logits, y[ix]) * len(ix) / len(y)
                    assert torch.isfinite(loss)
                    loss.backward()
                    total += float(loss.detach())
                grads = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
                assert grads and all((torch.isfinite(p.grad).all() for p in grads))
                if active is None:
                    active = sum((p.numel() for p in grads))
                opt.step()
                sched.step()
                hist.append({'epoch': epoch, 'loss': total, 'lr': opt.param_groups[0]['lr']})
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            torch.save({'model': model.state_dict(), 'cwt_min': front.lo, 'cwt_max': front.hi}, dest / 'model.pt')
            c.write(dest / 'history.json', hist)
            c.write(dest / 'TRAIN.json', {'records_per_class': n, 'windows_per_record': 12, 'windows_per_class': 12 * n, 'unique_labelled_seconds_per_class': 36.864000000000004 / 6 * n, 'epochs': 300, 'training_seconds': seconds, 'first_loss': hist[0]['loss'], 'last_loss': hist[-1]['loss'], 'registered_parameters': sum((p.numel() for p in model.parameters())), 'trainable_parameters': sum((p.numel() for p in model.parameters() if p.requires_grad)), 'active_parameters': active, 'serialized_bytes': (dest / 'model.pt').stat().st_size, 'peak_training_allocated_mib': torch.cuda.max_memory_allocated() / 2 ** 20, 'source_cwt_min': front.lo, 'source_cwt_max': front.hi})
            print('TRAIN tscmamba', fold, n, hist[-1]['loss'], seconds, flush=True)
            del model, opt, x, z, raw_cwt, z_np
            gc.collect()
            torch.cuda.empty_cache()
    rows = []
    for fold in c.FOLDS:
        states = {}
        models = {}
        scores = {n: [] for n in c.LEVELS}
        for n in c.LEVELS:
            dest = out / f'records{n}' / fold
            state = torch.load(dest / 'model.pt', map_location='cpu', weights_only=True)
            m = TSCMamba(c.CLASSES).to(device)
            m.load_state_dict(state['model'])
            m.eval()
            states[n] = state
            models[n] = m
        split = spec['splits'][fold]
        with torch.inference_mode():
            for (k, index) in enumerate(split['evaluation']):
                raw = c.data.normalize(c.data.eval_windows('mcc5', index))
                raw_cwt = SourceCWT()._raw(raw)
                x = torch.as_tensor(raw, device=device)
                for n in c.LEVELS:
                    st = states[n]
                    z = torch.as_tensor((raw_cwt - st['cwt_min']) / (st['cwt_max'] - st['cwt_min']), device=device)
                    scores[n].append(torch.cat([models[n](a, b).softmax(-1) for (a, b) in zip(z.split(4), x.split(4))]).mean(0).cpu().numpy())
                if k % 20 == 0:
                    print('EVAL tscmamba', fold, k, flush=True)
        labels = np.asarray([spec['records'][i]['label'] for i in split['evaluation']])
        for n in c.LEVELS:
            dest = out / f'records{n}' / fold
            p = np.stack(scores[n])
            row = {'fold': fold, 'records_per_class': n, **c.metrics(labels, p), **c.read(dest / 'TRAIN.json')}
            c.write(dest / 'RESULT.json', row)
            np.savez_compressed(dest / 'predictions.npz', labels=labels, probabilities=p)
            rows.append(row)
        del models
        gc.collect()
        torch.cuda.empty_cache()
    summary = []
    for n in c.LEVELS:
        q = [r for r in rows if r['records_per_class'] == n]
        summary.append({'records_per_class': n, 'macro_f1': float(np.mean([r['macro_f1'] for r in q])), 'accuracy': float(np.mean([r['accuracy'] for r in q])), 'folds': q})
    verify_plan()
    c.write(out / 'RESULTS.json', {'status': 'complete', 'method': 'tscmamba', 'seed': 41, 'epochs': 300, 'summary': summary, 'wall_seconds': time.perf_counter() - started_all})
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--gpu', type=int, required=True)
    run(p.parse_args().gpu)
