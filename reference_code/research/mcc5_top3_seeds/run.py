import argparse, gc, importlib, os, pickle, time
from pathlib import Path
import numpy as np
import torch
from research.mcc5_all13_scaling import common as base, models
from research.medformer_efficient_restart.run import atomic_save, capture_rng, restore_rng
B = Path(__file__).resolve().parent
PACKAGES = {4: 'research.mcc5_all13_scaling', 8: 'research.mcc5_extended_exposure.windows8', 12: 'research.mcc5_extended_exposure.windows12'}

def verify():
    plan = base.read(B / 'PLAN.json')
    for (p, h) in plan['hashes'].items():
        assert base.digest(base.ROOT / p) == h, p
    return plan

def modules(w):
    c = importlib.import_module(PACKAGES[w] + '.common')
    p = c.read(c.B / 'PLAN.json')
    for (path, h) in p['hashes'].items():
        assert c.digest(c.ROOT / path) == h, path
    return c

def root(method, seed, w, c):
    if seed == 41:
        return c.B / f'runs/{method}/seed41'
    return B / f'runs/windows{w}/{method}/seed{seed}'

def run(method, seed, w, gpu):
    plan = verify()
    assert dict(method=method, seed=seed, windows=w) in plan['jobs']
    c = modules(w)
    spec = c.roles()
    out = root(method, seed, w, c)
    if (out / 'RESULTS.json').exists():
        return
    c.write(out / 'ROLES.json', spec)
    progress = B / f'PROGRESS_{method}_{w}_{seed}.json'

    def report(**kw):
        c.write(progress, dict(method=method, seed=seed, windows=w, updated=time.time(), **kw))
    torch.set_num_threads(4)
    neural = method != 'minirocket'
    if neural:
        device = f'cuda:{gpu}'
        torch.cuda.set_device(device)
        assert os.environ.get('CUDA_LAUNCH_BLOCKING', '0') == '0'
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        from research.bearing_top3_seeds.run import mini_tools
        (rocket, seed_numba, RidgeClassifierCV) = mini_tools()
    started_all = time.perf_counter()
    for fold in c.FOLDS:
        for n in c.LEVELS:
            dest = out / f'records{n}/{fold}'
            dest.mkdir(parents=True, exist_ok=True)
            if (dest / 'TRAIN.json').exists():
                continue
            ids = spec['splits'][fold]['source_by_level'][str(n)]
            assert not set(ids) & set(spec['splits'][fold]['evaluation'])
            report(stage='training', fold=fold, records=n, epoch=0)
            c.write(dest / 'PROVENANCE.json', dict(method=method, fold=fold, records_per_class=n, windows_per_record=w, seconds_per_class=n * w * 0.512, seed=seed, head_seed=seed + 1000, epochs=300 if neural else None, terminal_only=True, source_only=True, support_ids=[spec['records'][i]['id'] for i in ids], protocol_hash=c.digest(B / 'PROTOCOL.md'), review_hash=c.digest(B / 'MATH_REVIEW.md')))
            if neural:
                torch.manual_seed(seed)
                np.random.seed(seed)
                (x, y, _) = c.source_tensors(spec, fold, n, device)
                model = models.build(method, c.CLASSES, device, seed)
                opt = torch.optim.Adam(model.parameters(), lr=0.0005)
                sched = torch.optim.lr_scheduler.ExponentialLR(opt, 0.99)
                rng = np.random.default_rng(seed + 1000)
                history = []
                active = None
                last = 0
                prior = 0.0
                checkpoint = dest / 'RESUME.pt'
                if checkpoint.exists():
                    state = torch.load(checkpoint, map_location=device, weights_only=False)
                    assert state['runner_hash'] == c.digest(Path(__file__))
                    model.load_state_dict(state['model'])
                    opt.load_state_dict(state['optimizer'])
                    sched.load_state_dict(state['scheduler'])
                    last = state['epoch']
                    history = state['history']
                    active = state['active']
                    prior = state['seconds']
                    restore_rng(state['rng'], rng)
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                start = time.perf_counter()
                for epoch in range(last + 1, 301):
                    model.train()
                    order = rng.permutation(len(y))
                    opt.zero_grad(set_to_none=True)
                    losses = []
                    for j in range(0, len(y), 4):
                        ix = order[j:j + 4]
                        z = model(x[ix])
                        assert z.shape == (len(ix), c.CLASSES)
                        loss = model.loss(z, y[ix]) * len(ix) / len(y)
                        loss.backward()
                        losses.append(loss.detach())
                    grads = [p for p in model.parameters() if p.requires_grad and p.grad is not None]
                    assert grads
                    total = torch.stack(losses).double().sum()
                    finite = torch.stack([torch.isfinite(p.grad).all() for p in grads] + [torch.isfinite(total)]).all()
                    values = torch.stack([total, finite.to(total.dtype)]).cpu().tolist()
                    assert values[1] == 1
                    if active is None:
                        active = sum((p.numel() for p in grads))
                    opt.step()
                    sched.step()
                    history.append(dict(epoch=epoch, loss=values[0], lr=opt.param_groups[0]['lr']))
                    if epoch % 25 == 0:
                        torch.cuda.synchronize()
                        elapsed = prior + time.perf_counter() - start
                        atomic_save(dict(model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(), rng=capture_rng(rng), epoch=epoch, history=history, active=active, seconds=elapsed, runner_hash=c.digest(Path(__file__))), checkpoint)
                        report(stage='training', fold=fold, records=n, epoch=epoch, loss=values[0], seconds=elapsed, gpu=gpu)
                        print('EPOCH', method, w, seed, fold, n, epoch, values[0], flush=True)
                torch.cuda.synchronize()
                elapsed = prior + time.perf_counter() - start
                atomic_save(model.state_dict(), dest / 'model.pt')
                c.write(dest / 'history.json', history)
                train = dict(epochs=300, training_seconds=elapsed, registered_parameters=sum((p.numel() for p in model.parameters())), active_parameters=active, serialized_bytes=(dest / 'model.pt').stat().st_size, peak_training_allocated_mib=torch.cuda.max_memory_allocated() / 2 ** 20, first_loss=history[0]['loss'], last_loss=history[-1]['loss'])
                del model, opt, x, y
                gc.collect()
                torch.cuda.empty_cache()
            else:
                x = c.data.normalize(c.raw_windows(spec, ids, w))
                y = np.arange(c.CLASSES).repeat(w * n)
                seed_numba(seed)
                np.random.seed(seed)
                start = time.perf_counter()
                params = rocket.fit(x, num_features=10000)
                features = rocket.transform(x, params)
                assert features.shape == (len(y), 9996) and np.isfinite(features).all()
                mean = features.mean(0, dtype=np.float64)
                scale = np.linalg.norm(features - mean, axis=0)
                scale[scale < 1e-12] = 1
                clf = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
                clf.fit((features - mean) / scale, y)
                model = dict(parameters=params, mean=mean, scale=scale, classifier=clf)
                with (dest / 'model.pkl').open('wb') as f:
                    pickle.dump(model, f)
                train = dict(epochs=None, training_seconds=time.perf_counter() - start, feature_count=9996, learned_linear_coefficients=int(clf.coef_.size + clf.intercept_.size), serialized_bytes=(dest / 'model.pkl').stat().st_size)
            c.write(dest / 'TRAIN.json', dict(records_per_class=n, windows_per_record=w, windows_per_class=n * w, unique_labelled_seconds_per_class=n * w * 0.512, timing_note='shared host; checkpoint/log overhead included; not isolated inference timing', **train))
    rows = []
    for fold in c.FOLDS:
        ids = spec['splits'][fold]['evaluation']
        for n in c.LEVELS:
            dest = out / f'records{n}/{fold}'
            if (dest / 'RESULT.json').exists():
                rows.append(c.read(dest / 'RESULT.json'))
                continue
            if neural:
                model = models.build(method, c.CLASSES, device, seed)
                model.load_state_dict(torch.load(dest / 'model.pt', map_location=device, weights_only=True))
                model.eval()
            else:
                with (dest / 'model.pkl').open('rb') as f:
                    model = pickle.load(f)
            saved = c.read(dest / 'EVAL_PROGRESS.json') if (dest / 'EVAL_PROGRESS.json').exists() else {}
            for (k, index) in enumerate(ids):
                if str(index) in saved:
                    continue
                if neural:
                    with torch.inference_mode():
                        x = c.eval_record(index, device)
                        p = torch.cat([model.scores(model(q)) for q in x.split(16)]).mean(0).cpu().numpy()
                else:
                    x = c.data.normalize(c.data.eval_windows('mcc5', index))
                    f = rocket.transform(x, model['parameters'])
                    p = model['classifier'].decision_function((f - model['mean']) / model['scale']).mean(0)
                assert p.shape == (c.CLASSES,) and np.isfinite(p).all()
                saved[str(index)] = p.tolist()
                c.write(dest / 'EVAL_PROGRESS.json', saved)
                report(stage='evaluation', fold=fold, records=n, record=k + 1, total=len(ids))
            labels = np.array([spec['records'][i]['label'] for i in ids])
            probs = np.array([saved[str(i)] for i in ids])
            row = {**c.read(dest / 'TRAIN.json'), **c.metrics(labels, probs), 'fold': fold, 'records_per_class': n}
            rows.append(row)
            np.savez_compressed(dest / 'predictions.npz', labels=labels, scores=probs, ids=[spec['records'][i]['id'] for i in ids])
            c.write(dest / 'RESULT.json', row)
            del model
            gc.collect()
            if neural:
                torch.cuda.empty_cache()
    summary = []
    for n in c.LEVELS:
        rr = [r for r in rows if r['records_per_class'] == n]
        summary.append(dict(records_per_class=n, macro_f1=float(np.mean([r['macro_f1'] for r in rr])), accuracy=float(np.mean([r['accuracy'] for r in rr])), folds=rr))
    verify()
    c.write(out / 'RESULTS.json', dict(status='complete', method=method, seed=seed, windows=w, summary=summary, wall_seconds=time.perf_counter() - started_all))
    report(stage='complete')
    print('COMPLETE', method, w, seed, flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('method', choices=['dualres', 'mambasl', 'minirocket'])
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--windows', type=int, required=True)
    p.add_argument('--gpu', type=int, default=0)
    a = p.parse_args()
    run(a.method, a.seed, a.windows, a.gpu)
