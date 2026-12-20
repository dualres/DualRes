import argparse, gc, time
from pathlib import Path
import numpy as np
import torch
from . import common as c
from . import models

def verify_plan():
    plan = c.read(c.B / 'PLAN.json')
    for (path, want) in plan['hashes'].items():
        assert c.digest(c.ROOT / path) == want, path
    assert plan['status'] == 'frozen' and plan['epochs'] == 300 and (plan['levels'] == list(c.LEVELS))
    return plan

def run(method, gpu):
    plan = verify_plan()
    assert method in models.NEURAL
    device = f'cuda:{gpu}'
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    spec = c.roles()
    c.audit_roles(spec)
    out = c.B / 'runs' / method / 'seed41'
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
            assert not dest.exists(), f'preserve interrupted fit: {dest}'
            dest.mkdir(parents=True)
            torch.manual_seed(c.SEED)
            np.random.seed(c.SEED)
            (x, y, ids) = c.source_tensors(spec, fold, n, device)
            model = models.build(method, c.CLASSES, device, c.SEED)
            opt = torch.optim.Adam(model.parameters(), lr=0.0005)
            sched = torch.optim.lr_scheduler.ExponentialLR(opt, 0.99)
            rng = np.random.default_rng(1041)
            history = []
            active = None
            c.write(dest / 'PROVENANCE.json', {'method': method, 'fold': fold, 'records_per_class': n, 'windows_per_record': 12, 'seconds_per_class': 36.864000000000004 / 6 * n, 'seed': 41, 'head_seed': 1041, 'epochs': 300, 'terminal_only': True, 'support_ids': [spec['records'][i]['id'] for i in ids], 'protocol_hash': c.digest(c.B / 'PROTOCOL.md'), 'review_hash': c.digest(c.B / 'MATH_REVIEW.md'), 'config': model.config})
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
                    z = model(x[ix])
                    assert z.shape == (len(ix), c.CLASSES) and torch.isfinite(z).all()
                    loss = model.loss(z, y[ix]) * len(ix) / len(y)
                    assert torch.isfinite(loss)
                    loss.backward()
                    total += float(loss.detach())
                grads = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
                assert grads and all((torch.isfinite(p.grad).all() for p in grads))
                if active is None:
                    active = sum((p.numel() for p in grads))
                opt.step()
                sched.step()
                history.append({'epoch': epoch, 'loss': total, 'lr': opt.param_groups[0]['lr']})
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            torch.save(model.state_dict(), dest / 'model.pt')
            c.write(dest / 'history.json', history)
            c.write(dest / 'TRAIN.json', {'records_per_class': n, 'windows_per_record': 12, 'windows_per_class': 12 * n, 'unique_labelled_seconds_per_class': 36.864000000000004 / 6 * n, 'epochs': 300, 'training_seconds': seconds, 'first_loss': history[0]['loss'], 'last_loss': history[-1]['loss'], 'registered_parameters': sum((p.numel() for p in model.parameters())), 'trainable_parameters': sum((p.numel() for p in model.parameters() if p.requires_grad)), 'active_parameters': active, 'serialized_bytes': (dest / 'model.pt').stat().st_size, 'peak_training_allocated_mib': torch.cuda.max_memory_allocated() / 2 ** 20})
            print('TRAIN', method, fold, n, history[-1]['loss'], seconds, flush=True)
            del model, opt, x, y
            gc.collect()
            torch.cuda.empty_cache()
    rows = []
    for fold in c.FOLDS:
        split = spec['splits'][fold]
        for n in c.LEVELS:
            dest = out / f'records{n}' / fold
            model = models.build(method, c.CLASSES, device, c.SEED)
            model.load_state_dict(torch.load(dest / 'model.pt', map_location=device, weights_only=True))
            model.eval()
            probs = []
            with torch.inference_mode():
                for (k, index) in enumerate(split['evaluation']):
                    x = c.eval_record(index, device)
                    probs.append(torch.cat([model.scores(model(q)) for q in x.split(16)]).mean(0).cpu().numpy())
                    if k % 40 == 0:
                        print('EVAL', method, fold, n, k, flush=True)
            labels = np.asarray([spec['records'][i]['label'] for i in split['evaluation']])
            probs = np.stack(probs)
            row = {'fold': fold, 'records_per_class': n, **c.metrics(labels, probs), **c.read(dest / 'TRAIN.json')}
            c.write(dest / 'RESULT.json', row)
            np.savez_compressed(dest / 'predictions.npz', labels=labels, probabilities=probs)
            rows.append(row)
            del model
            gc.collect()
            torch.cuda.empty_cache()
    summary = []
    for n in c.LEVELS:
        q = [r for r in rows if r['records_per_class'] == n]
        summary.append({'records_per_class': n, 'macro_f1': float(np.mean([r['macro_f1'] for r in q])), 'accuracy': float(np.mean([r['accuracy'] for r in q])), 'folds': q})
    verify_plan()
    c.write(out / 'RESULTS.json', {'status': 'complete', 'method': method, 'seed': 41, 'epochs': 300, 'levels': list(c.LEVELS), 'summary': summary, 'wall_seconds': time.perf_counter() - started_all})
    print('COMPLETE', method, [(r['records_per_class'], r['macro_f1']) for r in summary], flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('method', choices=models.NEURAL)
    p.add_argument('--gpu', type=int, required=True)
    a = p.parse_args()
    run(a.method, a.gpu)
