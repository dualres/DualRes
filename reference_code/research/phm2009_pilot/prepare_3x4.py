import hashlib, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
B = ROOT / 'research/phm2009_3x4'
B.mkdir(exist_ok=True)

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def write(p, x):
    p.write_text(json.dumps(x, indent=2), encoding='utf-8')
spec = read(ROOT / 'research/nonbearing_campaign/ROLES_phm2009.json')
lengths = {r['id']: r['samples'] for r in read(ROOT / 'research/nonbearing_campaign/CACHE_phm2009.json')['items']}
for (fold, repeat, load, speeds) in [('P1', 1, 'high', [30, 35, 40]), ('P2', 2, 'low', [50, 45, 40])]:
    s = spec['splits'][fold]
    ids = []
    for label in range(14):
        for speed in speeds:
            matches = [i for (i, r) in enumerate(spec['records']) if r['label'] == label and r['repeat'] == repeat and (r['load'] == load) and (r['speed'] == speed)]
            assert len(matches) == 1
            ids.extend(matches)
    assert len(ids) == 42 and (not set(ids) & set(s['evaluation']))
    assert all((lengths[spec['records'][i]['id']] >= 64000 + 4 * 32768 for i in ids))
    s['support'] = ids
    s['source'] = ids
    s['source_speed_order'] = speeds
write(B / 'ROLES.json', spec)
s = (ROOT / 'research/phm2009_pilot/run.py').read_text(encoding='utf-8-sig')
s = s.replace("spec=data.read(data.B/f'ROLES_{ds}.json')", "spec=data.read(Path(__file__).parent/'ROLES.json')")
s = s.replace("data.support_windows(ds,s['support'],3)", "support_windows(s['support'])")
s = s.replace('repeat_interleave(3)', 'repeat_interleave(12)').replace('range(1,101)', 'range(1,301)').replace('steps=100', 'steps=300')
s = s.replace('def verify():', "def support_windows(ids):\n    rows=[]\n    for i in ids:\n        a=data.raw('phm2009',i)\n        rows.extend(np.asarray(a[64000+j*32768:64000+(j+1)*32768],dtype=np.float32) for j in range(4))\n    return np.stack(rows)\n\ndef verify():")
(B / 'run.py').write_text(s, encoding='utf-8')
doc = '# PHM2009 MCC5-setting pilot\n\nPASS mathematical review: reuse nonbearing_campaign/MATH_REVIEW.md for unchanged\narchitectures, CE, resampling and evaluation. This amendment changes source exposure\nto the selected MCC5 setting:3 recordings x4 disjoint .512s windows/class=6.144s/class,\n300 terminal updates, Adam5e-4, exponential decay.99, accumulated microbatch4.\nSeed41; DualRes GPU0 and MambaSL GPU1, bothfolds. Two CPU threads per worker.\n\nPHM source conditions fixed prospectively by nearest speeds at the original load/repeat:\nP1 high load/repeat1 at30,35,40Hz; P2 low load/repeat2 at50,45,40Hz.\nSupport windows start1s in each recording; end3.048s. Opposite-repeat evaluation\nunchanged140 recordings/fold.42 source recordings/fold,168windows,14labels.\nBoth source fits before evaluation; no checkpoint/target tuning. No automatic extension.\nCached acquisition checks reused; source length/count/disjointness assertions PASS\nin prepare_3x4.py, finite source logits/loss/gradients checked before optimizer steps.\n\nPrior1.024s/100-update pilot finished before correction and remains separately preserved;\nits metrics did not choose conditions or settings. MCC5 training recipe is transferred,\nnot a claim that it is optimal for PHM. Shared-host fit times are not isolated latency.\n'
(B / 'PROTOCOL.md').write_text(doc, encoding='utf-8')
prior = read(ROOT / 'research/phm2009_pilot/PLAN.json')
paths = [p for p in prior['hashes'] if not p.startswith('research/phm2009_pilot/')]
paths += ['research/phm2009_3x4/' + p for p in ['run.py', 'PROTOCOL.md', 'ROLES.json']]
prior['hashes'] = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}
prior.update(steps=300, windows_per_class=12, unique_seconds_per_class=6.144)
write(B / 'PLAN.json', prior)
print('Frozen: 2 models, 2 folds, 3x4 nonoverlapping windows, 300 updates')
