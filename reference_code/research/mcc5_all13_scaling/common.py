import hashlib, json
from pathlib import Path
import numpy as np
import torch
from research.nonbearing_campaign import data
ROOT = Path(__file__).resolve().parents[2]
B = Path(__file__).resolve().parent
LEVELS = (1, 2, 3, 4, 6)
FOLDS = ('M1', 'M2')
CLASSES = 8
WIN = data.WIN
SEED = 41
ORDERS = {'M1': ['1000rpm_10Nm', '3000rpm_20Nm', '2000rpm_10Nm', '1000rpm_20Nm', '3000rpm_10Nm', '2000rpm_20Nm'], 'M2': ['20Nm-3000rpm', '10Nm-1000rpm', '10Nm-2000rpm', '20Nm-1000rpm', '10Nm-3000rpm', '20Nm-2000rpm']}

def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    tmp.replace(path)

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda : f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def roles():
    base = data.read(data.B / 'ROLES_mcc5.json')
    recs = base['records']
    cfg = {'M1': ('torque_circulation', 'L', 'speed_circulation'), 'M2': ('speed_circulation', 'H', 'torque_circulation')}
    splits = {}
    for (fold, (mode, severity, eval_mode)) in cfg.items():
        by = {}
        for n in LEVELS:
            source = []
            for label in range(CLASSES):
                rows = [i for (i, r) in enumerate(recs) if r['label'] == label and r['mode'] == mode and (r['severity'] == (severity if r['fault'] not in ('health', 'miss_teeth') else 'none')) and (r['condition'] in ORDERS[fold][:n])]
                rows.sort(key=lambda i: ORDERS[fold].index(recs[i]['condition']))
                assert len(rows) == n
                source.extend(rows)
            by[str(n)] = source
        evaluation = [i for (i, r) in enumerate(recs) if r['mode'] == eval_mode]
        assert all((not set(by[str(n)]) & set(evaluation) for n in LEVELS))
        assert all((set(by[str(a)]).issubset(by[str(b)]) for (a, b) in zip(LEVELS, LEVELS[1:])))
        splits[fold] = {'source_by_level': by, 'evaluation': evaluation, 'condition_order': ORDERS[fold]}
    return {'records': recs, 'splits': splits}

def raw_windows(spec, indices, per_record=4):
    start = 15 * 64000
    grouped = [[] for _ in range(CLASSES)]
    for idx in indices:
        r = spec['records'][idx]
        a = data.raw('mcc5', idx)
        assert start + per_record * WIN <= len(a)
        grouped[r['label']].extend((np.asarray(a[start + j * WIN:start + (j + 1) * WIN], dtype=np.float32) for j in range(per_record)))
    expected = len(indices) // CLASSES * per_record
    assert all((len(q) == expected for q in grouped))
    return np.stack([w for q in grouped for w in q])

def source_tensors(spec, fold, n, device):
    ids = spec['splits'][fold]['source_by_level'][str(n)]
    raw = raw_windows(spec, ids, 4)
    x = data.normalize(raw)
    y = np.repeat(np.arange(CLASSES), 4 * n)
    assert x.shape == (CLASSES * 4 * n, WIN) and len(y) == len(x) and np.isfinite(x).all()
    return (torch.as_tensor(x, device=device), torch.as_tensor(y, device=device), ids)

def eval_record(index, device):
    return torch.as_tensor(data.normalize(data.eval_windows('mcc5', index)), device=device)

def metrics(y, p):
    return data.metrics(np.asarray(y), np.asarray(p))

def audit_roles(spec):
    for (fold, s) in spec['splits'].items():
        for n in LEVELS:
            ids = s['source_by_level'][str(n)]
            assert len(ids) == CLASSES * n and (not set(ids) & set(s['evaluation']))
            assert np.bincount([spec['records'][i]['label'] for i in ids], minlength=CLASSES).tolist() == [n] * CLASSES
            x = raw_windows(spec, ids, 4)
            assert x.shape == (CLASSES * n * 4, WIN)
        assert WIN == 32768
    return True
