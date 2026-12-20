import os, pickle, sys, time
import numpy as np
from . import common as c
sys.path.insert(0, str(c.ROOT / 'research/supervised_classification/deps'))
os.environ['NUMBA_CACHE_DIR'] = str(c.ROOT / 'research/supervised_classification/numba_cache_importable_v2')
from numba import njit, set_num_threads
from sklearn.linear_model import RidgeClassifierCV
source = c.ROOT / 'external/supervised_classifiers/MiniRocket/code/minirocket.py'
sys.path.insert(0, str(source.parent))
import minirocket as rocket

@njit
def seed_numba(v):
    np.random.seed(v)

def verify_plan():
    p = c.read(c.B / 'PLAN.json')
    for (path, want) in p['hashes'].items():
        assert c.digest(c.ROOT / path) == want, path
    return p

def run():
    verify_plan()
    set_num_threads(4)
    spec = c.roles()
    c.audit_roles(spec)
    out = c.B / 'runs' / 'minirocket' / 'seed41'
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
            x = c.data.normalize(c.raw_windows(spec, ids, 12))
            y = np.arange(c.CLASSES).repeat(12 * n)
            seed_numba(41)
            np.random.seed(41)
            started = time.perf_counter()
            params = rocket.fit(x, num_features=10000)
            features = rocket.transform(x, params)
            assert features.shape == (len(y), 9996) and np.isfinite(features).all()
            mean = features.mean(0, dtype=np.float64)
            scale = np.linalg.norm(features - mean, axis=0)
            scale[scale < 1e-12] = 1.0
            clf = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))
            clf.fit((features - mean) / scale, y)
            seconds = time.perf_counter() - started
            model = {'parameters': params, 'mean': mean, 'scale': scale, 'classifier': clf}
            with (dest / 'model.pkl').open('wb') as f:
                pickle.dump(model, f)
            assert np.isfinite(clf.decision_function((features - mean) / scale)).all()
            c.write(dest / 'TRAIN.json', {'records_per_class': n, 'windows_per_record': 12, 'windows_per_class': 12 * n, 'unique_labelled_seconds_per_class': 36.864000000000004 / 6 * n, 'epochs': None, 'training_seconds': seconds, 'loss_curve': None, 'learned_linear_coefficients': int(clf.coef_.size + clf.intercept_.size), 'feature_count': 9996, 'registered_parameters': None, 'parameter_basis': '9996 MiniRocket features + ridge coefficients', 'serialized_bytes': (dest / 'model.pkl').stat().st_size})
            c.write(dest / 'PROVENANCE.json', {'method': 'minirocket', 'fold': fold, 'records_per_class': n, 'support_ids': [spec['records'][i]['id'] for i in ids], 'seed': 41, 'source_only': True, 'source_sha256': c.digest(source), 'protocol_hash': c.digest(c.B / 'PROTOCOL.md'), 'review_hash': c.digest(c.B / 'MATH_REVIEW.md')})
            print('TRAIN minirocket', fold, n, seconds, flush=True)
    rows = []
    for fold in c.FOLDS:
        split = spec['splits'][fold]
        for n in c.LEVELS:
            dest = out / f'records{n}' / fold
            with (dest / 'model.pkl').open('rb') as f:
                model = pickle.load(f)
            scores = []
            for index in split['evaluation']:
                x = c.data.normalize(c.data.eval_windows('mcc5', index))
                feat = rocket.transform(x, model['parameters'])
                score = model['classifier'].decision_function((feat - model['mean']) / model['scale'])
                scores.append(score.mean(0))
            labels = np.asarray([spec['records'][i]['label'] for i in split['evaluation']])
            scores = np.stack(scores)
            row = {'fold': fold, 'records_per_class': n, **c.metrics(labels, scores), **c.read(dest / 'TRAIN.json')}
            c.write(dest / 'RESULT.json', row)
            np.savez_compressed(dest / 'predictions.npz', labels=labels, scores=scores)
            rows.append(row)
    summary = []
    for n in c.LEVELS:
        q = [r for r in rows if r['records_per_class'] == n]
        summary.append({'records_per_class': n, 'macro_f1': float(np.mean([r['macro_f1'] for r in q])), 'accuracy': float(np.mean([r['accuracy'] for r in q])), 'folds': q})
    verify_plan()
    c.write(out / 'RESULTS.json', {'status': 'complete', 'method': 'minirocket', 'seed': 41, 'summary': summary, 'wall_seconds': time.perf_counter() - started_all})
if __name__ == '__main__':
    run()
