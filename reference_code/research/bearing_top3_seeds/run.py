"""Missing classical seeds; original neural seeds reused without retraining."""
import argparse, contextlib, json, pickle, time, sys, os
from pathlib import Path
sys.path.insert(0, '/home/reviewer/aeon_1_2_deps')
import numpy as np
import torch
from research.supervised_classification import candidate as c
B = Path(__file__).resolve().parent
c.DEV = 'cpu'
torch.set_num_threads(4)

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def write(p, obj):
    c.write(p, obj)

def verify():
    p = read(B / 'PLAN.json')
    for (path, h) in p['hashes'].items():
        assert c.digest(c.ROOT / path) == h, path
    return p

def original(ds, method):
    return c.B / f'comparisons/closed_form/standard/{ds}/minirocket'

def vote(pred, classes):
    assert len(pred) and np.isin(pred, np.arange(classes)).all()
    return np.bincount(pred.astype(int), minlength=classes) / len(pred)

def mini_tools():
    os.environ['NUMBA_CACHE_DIR'] = str(B / 'numba_cache')
    sys.path.insert(0, str(c.ROOT / 'external/supervised_classifiers/MiniRocket/code'))
    from numba import njit, set_num_threads
    from numba import config
    config.CACHE_DIR = str(B / 'numba_cache')
    import minirocket as rocket
    from sklearn.linear_model import RidgeClassifierCV

    @njit
    def seed_numba(seed):
        np.random.seed(seed)
    set_num_threads(4)
    return (rocket, seed_numba, RidgeClassifierCV)

def windows(ds, ids, n, spec, method):
    return c.windows(ds, ids, n, spec).numpy()

def load_model(path, method):
    with path.open('rb') as f:
        return pickle.load(f)

def scores(model, x, method, classes):
    (rocket, _, _) = mini_tools()
    f = rocket.transform(x, model['parameters'])
    return model['classifier'].decision_function((f - model['mean']) / model['scale'])

def run(ds, method, seed):
    assert method == 'minirocket', method
    plan = verify()
    assert dict(dataset=ds, method=method, seed=seed) in plan['jobs']
    out = B / f'runs/{ds}/{method}/seed{seed}'
    if (out / 'RESULTS.json').exists():
        return
    spec = c.data.roles(ds)
    classes = c.DATASETS[ds][2]
    write(out / 'ROLES.json', spec)
    jobs = []
    for (fold, split) in spec['splits'].items():
        ids = c.data.supports(split)
        assert set(ids) <= set(split['source']) and (not set(split['source']) & set(split['evaluation']))
        assert [spec['records'][i]['label'] for i in ids] == list(range(classes))
        dest = out / f'folds/{fold}'
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / 'model.pkl'
        if not (dest / 'TRAIN.json').exists():
            x = windows(ds, ids, 3, spec, method)
            y = np.arange(classes).repeat(3)
            write(out / 'STATUS.json', dict(stage='fit', fold=fold, updated=time.time()))
            t = time.perf_counter()
            (rocket, seed_numba, RidgeClassifierCV) = mini_tools()
            seed_numba(seed)
            np.random.seed(seed)
            params = rocket.fit(x, num_features=10000)
            f = rocket.transform(x, params)
            assert f.shape == (len(y), 9996) and np.isfinite(f).all()
            mean = f.mean(0, dtype=np.float64)
            scale = np.linalg.norm(f - mean, axis=0)
            scale[scale < 1e-12] = 1
            head = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
            head.fit((f - mean) / scale, y)
            model = dict(parameters=params, mean=mean, scale=scale, classifier=head)
            with path.open('wb') as stream:
                pickle.dump(model, stream)
            elapsed = time.perf_counter() - t
            restored = load_model(path, method)
            np.testing.assert_array_equal(scores(model, x, method, classes), scores(restored, x, method, classes))
            write(dest / 'TRAIN.json', dict(training_seconds=elapsed, serialized_bytes=path.stat().st_size, learned_linear_coefficients=int(head.coef_.size + head.intercept_.size), timing_scope='shared host CPU4threads; not isolated latency', reload_exact=True))
            print('TRAIN', ds, method, seed, fold, elapsed, flush=True)
        write(dest / 'PROVENANCE.json', dict(seed=seed, fold=fold, source_only=True, support_ids=[spec['records'][i]['id'] for i in ids], seconds_per_class=1.024, protocol_sha256=c.digest(B / 'PROTOCOL.md'), review_sha256=c.digest(B / 'MATH_REVIEW.md'), aggregation='mean decision scores'))
        jobs.append((fold, dest, path))
    rows = []
    for (fold, dest, path) in jobs:
        model = load_model(path, method)
        split = spec['splits'][fold]
        pred = []
        for (j, index) in enumerate(split['evaluation']):
            x = windows(ds, [index], c.DATASETS[ds][3], spec, method)
            p = scores(model, x, method, classes)
            assert p.shape == (len(x), classes) and np.isfinite(p).all()
            pred.append(p.mean(0))
            write(out / 'STATUS.json', dict(stage='evaluation', fold=fold, record=j + 1, total=len(split['evaluation']), updated=time.time()))
        labels = np.array([spec['records'][i]['label'] for i in split['evaluation']])
        pred = np.stack(pred)
        row = dict(fold=fold, **c.data.metrics(labels, pred))
        rows.append(row)
        np.savez_compressed(dest / 'predictions.npz', labels=labels, scores=pred, ids=[spec['records'][i]['id'] for i in split['evaluation']])
        write(dest / 'RESULT.json', row)
    verify()
    write(out / 'RESULTS.json', dict(status='complete', dataset=ds, method=method, seed=seed, rows=rows, macro_f1=float(np.mean([r['macro_f1'] for r in rows])), accuracy=float(np.mean([r['accuracy'] for r in rows]))))
    print('COMPLETE', ds, method, seed, flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dataset')
    p.add_argument('method')
    p.add_argument('--seed', type=int, required=True)
    a = p.parse_args()
    run(a.dataset, a.method, a.seed)
