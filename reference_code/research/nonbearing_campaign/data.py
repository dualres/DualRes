import hashlib, json, re, zipfile
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
ROOT = Path(__file__).resolve().parents[2]
B = Path(__file__).resolve().parent
CACHE = B / 'cache'
WIN = 32768
STRIDE = 16384
CLASSES = {'mcc5': 8, 'phm2009': 14}
LABELS = {'mcc5': ['health', 'miss_teeth', 'gear_wear', 'gear_pitting', 'teeth_crack', 'teeth_break', 'teeth_break_and_bearing_inner', 'teeth_break_and_bearing_outer'], 'phm2009': [f'helical {i}' for i in range(1, 7)] + [f'spur {i}' for i in range(1, 9)]}

def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    tmp.replace(path)

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda : f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()

def _mcc5_records():
    root = ROOT / 'research/nonbearing_datasets/mcc5_thu_v2/raw'
    out = []
    for p in sorted(root.glob('*.csv')):
        stem = p.stem
        mode = '_speed_circulation_' if '_speed_circulation_' in stem else '_torque_circulation_'
        (left, condition) = stem.split(mode)
        mode = mode.strip('_')
        severity = 'none'
        fault = left
        if left.rsplit('_', 1)[-1] in ('L', 'M', 'H'):
            (fault, severity) = left.rsplit('_', 1)
        out.append(dict(id=stem, label=LABELS['mcc5'].index(fault), fault=fault, severity=severity, mode=mode, condition=condition, path=str(p.relative_to(ROOT)).replace('\\', '/'), native_fs=12800, up=5, down=1, source_bytes=p.stat().st_size))
    assert len(out) == 240 and sorted(np.bincount([r['label'] for r in out]).tolist()) == sorted([12, 12, 36, 36, 36, 36, 36, 36])
    return out

def _phm_records():
    root = ROOT / 'research/nonbearing_datasets/phm2009_labeled_mirror/PHM2009 Gearbox/PHM_Society_2009_Competition_Expanded_txt'
    out = []
    pat = re.compile('(.+?)_(30|35|40|45|50)hz_(High|Low)_([12])$', re.I)
    for p in sorted(root.rglob('*.zip')):
        m = pat.fullmatch(p.stem)
        assert m, p
        case = m.group(1).lower()
        assert case in LABELS['phm2009']
        with zipfile.ZipFile(p) as z:
            info = z.infolist()
            assert len(info) == 1
            member = info[0]
        out.append(dict(id=p.stem, label=LABELS['phm2009'].index(case), case=case, speed=int(m.group(2)), load=m.group(3).lower(), repeat=int(m.group(4)), path=str(p.relative_to(ROOT)).replace('\\', '/'), member=member.filename, crc=member.CRC, source_bytes=p.stat().st_size, native_bytes=member.file_size, native_fs=200000 / 3, up=24, down=25))
    assert len(out) == 280 and set(np.bincount([r['label'] for r in out])) == {20}
    return out

def records(ds):
    return {'mcc5': _mcc5_records, 'phm2009': _phm_records}[ds]()

def build_roles(ds, recs):
    assert ds in CLASSES, ds
    by = {r['id']: i for (i, r) in enumerate(recs)}
    if ds == 'mcc5':

        def support(sev, mode, cond):
            ans = []
            for fault in LABELS[ds]:
                target = next((r for r in recs if r['fault'] == fault and r['severity'] == (sev if fault not in ('health', 'miss_teeth') else 'none') and (r['mode'] == mode) and (r['condition'] == cond)))
                ans.append(by[target['id']])
            return ans
        splits = {'M1': dict(support=support('L', 'torque_circulation', '1000rpm_10Nm'), evaluation=[i for (i, r) in enumerate(recs) if r['mode'] == 'speed_circulation']), 'M2': dict(support=support('H', 'speed_circulation', '20Nm-3000rpm'), evaluation=[i for (i, r) in enumerate(recs) if r['mode'] == 'torque_circulation'])}
    else:

        def ids(speed, load, repeat):
            return [next((i for (i, r) in enumerate(recs) if r['label'] == y and r['speed'] == speed and (r['load'] == load) and (r['repeat'] == repeat))) for y in range(14)]
        splits = {'P1': dict(support=ids(30, 'high', 1), evaluation=[i for (i, r) in enumerate(recs) if r['repeat'] == 2]), 'P2': dict(support=ids(50, 'low', 2), evaluation=[i for (i, r) in enumerate(recs) if r['repeat'] == 1])}
    for s in splits.values():
        s['source'] = list(s['support'])
        assert not set(s['source']) & set(s['evaluation'])
        assert [recs[i]['label'] for i in s['support']] == list(range(CLASSES[ds]))
    return dict(dataset=ds, labels=LABELS[ds], records=recs, splits=splits)

def load_native(ds, r):
    p = ROOT / r['path']
    if ds == 'mcc5':
        import pandas as pd
        return pd.read_csv(p, usecols=['gearbox_vibration_x'], dtype=np.float32)['gearbox_vibration_x'].to_numpy()
    with zipfile.ZipFile(p) as z:
        with z.open(r['member']) as f:
            return np.loadtxt(f, usecols=0, dtype=np.float32)

def cache_path(ds, r):
    return CACHE / ds / (r['id'] + '.npy')

def convert(ds, r):
    x = load_native(ds, r)
    assert x.ndim == 1 and len(x) >= WIN and np.isfinite(x).all()
    y = resample_poly(x, r['up'], r['down']).astype(np.float32)
    assert np.isfinite(y).all() and abs(len(y) - round(len(x) * r['up'] / r['down'])) <= 1
    return (x, y)

def prepare(ds):
    recs = records(ds)
    manifest = build_roles(ds, recs)
    (CACHE / ds).mkdir(parents=True, exist_ok=True)
    rows = []
    for (j, r) in enumerate(recs):
        dest = cache_path(ds, r)
        if not dest.exists():
            (x, y) = convert(ds, r)
            np.save(dest, y, allow_pickle=False)
        else:
            y = np.load(dest, mmap_mode='r')
        rows.append(dict(id=r['id'], samples=int(len(y)), bytes=dest.stat().st_size, sha256=sha(dest)))
        if (j + 1) % 10 == 0:
            print('CACHE', ds, j + 1, len(recs), flush=True)
    write(B / f'ROLES_{ds}.json', manifest)
    write(B / f'CACHE_{ds}.json', dict(status='complete', dataset=ds, items=rows))
    return manifest

def raw(ds, index):
    spec = read(B / f'ROLES_{ds}.json')
    return np.load(cache_path(ds, spec['records'][index]), mmap_mode='r')

def support_windows(ds, indices, n=3):
    spec = read(B / f'ROLES_{ds}.json')
    start = {'mcc5': 15 * 64000, 'phm2009': 64000}[ds]
    ans = []
    for i in indices:
        a = raw(ds, i)
        assert start + WIN + (n - 1) * STRIDE <= len(a)
        ans.extend((np.asarray(a[start + j * STRIDE:start + j * STRIDE + WIN], dtype=np.float32) for j in range(n)))
    return np.stack(ans)

def eval_windows(ds, index):
    a = raw(ds, index)
    n = 1 + (len(a) - WIN) // STRIDE
    return np.lib.stride_tricks.sliding_window_view(a, WIN)[::STRIDE][:n].astype(np.float32, copy=True)

def normalize(a):
    a = np.asarray(a, dtype=np.float32)
    a = a - a.mean(-1, keepdims=True)
    return a / np.maximum(np.sqrt(np.mean(a * a, axis=-1, keepdims=True)), 1e-10)

def metrics(y, p):
    from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
    labels = list(range(p.shape[1]))
    pred = p.argmax(1)
    return dict(macro_f1=float(f1_score(y, pred, labels=labels, average='macro', zero_division=0)), accuracy=float(accuracy_score(y, pred)), confusion=confusion_matrix(y, pred, labels=labels).tolist())
