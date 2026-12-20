import argparse, gc, time
from pathlib import Path
import numpy as np
import torch
from research.nonbearing_campaign import data, models

def verify():
    plan = data.read(Path(__file__).parent / 'PLAN.json')
    checks = data.read(data.B / 'CHECKS.json')
    assert checks['status'] == 'PASS'
    for (p, h) in plan['hashes'].items():
        assert data.sha(data.ROOT / p) == h, p
    return plan

def run(ds, method, seed, gpu):
    plan = verify()
    assert method in models.NEURAL and dict(dataset=ds, method=method, seed=seed) in plan['jobs']
    device = f'cuda:{gpu}'
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = Path(__file__).parent / 'runs' / ds / method / f'seed{seed}'
    if (out / 'RESULTS.json').exists():
        return
    spec = data.read(data.B / f'ROLES_{ds}.json')
    classes = data.CLASSES[ds]
    rows = []
    start = time.perf_counter()
    data.write(out / 'ROLES.json', spec)
    for (fold, s) in spec['splits'].items():
        dest = out / fold
        dest.mkdir(parents=True, exist_ok=True)
        if (dest / 'TRAIN.json').exists():
            assert (dest / 'model.pt').exists() and (dest / 'history.json').exists()
            continue
        assert not (dest / 'model.pt').exists() and (not (dest / 'history.json').exists())
        x = torch.as_tensor(data.normalize(data.support_windows(ds, s['support'], 3)), device=device)
        y = torch.arange(classes, device=device).repeat_interleave(3)
        m = models.build(method, classes, device, seed)
        rng = np.random.default_rng(seed + 1000)
        opt = torch.optim.Adam(m.parameters(), lr=0.0005)
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, 0.99)
        hist = []
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for step in range(1, 101):
            m.train()
            order = rng.permutation(len(y))
            opt.zero_grad(set_to_none=True)
            value = 0.0
            for j in range(0, len(y), 4):
                ix = order[j:j + 4]
                logits = m(x[ix])
                assert logits.shape == (len(ix), classes) and torch.isfinite(logits).all()
                loss = m.loss(logits, y[ix]) * len(ix) / len(y)
                assert torch.isfinite(loss)
                loss.backward()
                value += float(loss.detach())
            grads = [p.grad for p in m.parameters() if p.requires_grad and p.grad is not None]
            assert grads and all((torch.isfinite(g).all() for g in grads))
            opt.step()
            sched.step()
            hist.append(dict(step=step, loss=value, lr=opt.param_groups[0]['lr']))
            if step % 25 == 0:
                print('LOSS', ds, method, seed, fold, step, value, flush=True)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - t
        peak = torch.cuda.max_memory_allocated() / 2 ** 20
        torch.save(m.state_dict(), dest / 'model.pt')
        data.write(dest / 'history.json', hist)
        data.write(dest / 'TRAIN.json', dict(training_seconds=seconds, first_loss=hist[0]['loss'], last_loss=hist[-1]['loss'], registered_parameters=sum((p.numel() for p in m.parameters())), encoder_parameters=m.encoder_parameters(), classifier_parameters=sum((p.numel() for p in m.parameters())) - m.encoder_parameters(), peak_training_allocated_mib=peak, serialized_bytes=(dest / 'model.pt').stat().st_size, seed=seed, steps=100, support_ids=[spec['records'][i]['id'] for i in s['support']]))
        del m, opt, x, y
        gc.collect()
        torch.cuda.empty_cache()
    for (fold, s) in spec['splits'].items():
        dest = out / fold
        m = models.build(method, classes, device, seed).eval()
        m.load_state_dict(torch.load(dest / 'model.pt', map_location=device, weights_only=True))
        probs = []
        with torch.inference_mode():
            for (k, i) in enumerate(s['evaluation']):
                x = torch.as_tensor(data.normalize(data.eval_windows(ds, i)), device=device)
                chunk = 4
                p = torch.cat([m.scores(m(q)) for q in x.split(chunk)]).mean(0).cpu().numpy()
                probs.append(p)
                if k % 10 == 0:
                    print('EVAL', ds, method, seed, fold, k, len(s['evaluation']), flush=True)
        y = np.array([spec['records'][i]['label'] for i in s['evaluation']])
        p = np.stack(probs)
        metric = data.metrics(y, p)
        row = dict(fold=fold, **metric, **data.read(dest / 'TRAIN.json'))
        rows.append(row)
        np.savez_compressed(dest / 'predictions.npz', labels=y, probabilities=p, ids=[spec['records'][i]['id'] for i in s['evaluation']])
        data.write(dest / 'RESULT.json', row)
        del m
        gc.collect()
        torch.cuda.empty_cache()
    result = dict(status='complete', dataset=ds, method=method, seed=seed, rows=rows, macro_f1=float(np.mean([r['macro_f1'] for r in rows])), accuracy=float(np.mean([r['accuracy'] for r in rows])), elapsed_seconds=time.perf_counter() - start)
    verify()
    data.write(out / 'RESULTS.json', result)
    print('COMPLETE', ds, method, seed, result['macro_f1'], flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=list(data.CLASSES))
    p.add_argument('method', choices=models.NEURAL)
    p.add_argument('seed', type=int)
    p.add_argument('--gpu', type=int, default=1)
    a = p.parse_args()
    run(a.dataset, a.method, a.seed, a.gpu)
