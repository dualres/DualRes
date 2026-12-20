import hashlib, json
from pathlib import Path
B = Path(__file__).resolve().parent
ROOT = B.parents[1]
DATA = ['paderborn', 'cwru', 'kaist', 'uored', 'hust', 'ottawa', 'mcc5']
METHODS = ['dualres', 'mambasl', 'minirocket', 'tscmamba', 'medformer', 'moderntcn', 'patchtst', 'itransformer', 'crossformer']

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def write(p, a):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(a, indent=2), encoding='utf-8')

def main():
    assert not (B / 'PLAN.json').exists()
    jobs = []
    for ds in DATA:
        roles = ROOT / f'research/dualres_final_ablations/roles/{ds}.json'
        spec = read(roles)
        fold = next(iter(spec['splits']))
        split = spec['splits'][fold]
        idx = split['source_by_level']['3'][0] if ds == 'mcc5' else split.get('support', split.get('supports', {}).get('1'))[0]
        assert idx not in split['evaluation']
        for method in METHODS:
            if ds == 'mcc5':
                dest = ROOT / f'research/mcc5_all13_scaling/runs/{method}/seed41/records3/{fold}'
                kind = 'mcc5'
            elif method == 'dualres':
                dest = ROOT / f'research/stft_dualres_ossm/{ds}/runs/{fold}'
                kind = 'dualres'
            elif method == 'tscmamba':
                dest = ROOT / f'research/remaining_author_comparators/comparisons/{ds}/{method}/runs/{fold}/3windows'
                kind = 'tscmamba'
            elif method in ['patchtst', 'itransformer', 'crossformer']:
                dest = ROOT / f'research/author_protocol_comparison/comparisons/{ds}/{method}/runs/{fold}/3windows'
                kind = 'author'
            else:
                setting = 'closed_form' if method == 'minirocket' else 'steps100'
                dest = ROOT / f'research/supervised_classification/comparisons/{setting}/standard/{ds}/{method}/runs/{fold}/3windows'
                kind = 'supervised'
            cp = dest / ('model.pkl' if method == 'minirocket' else 'model.pt')
            assert cp.exists(), cp
            train = dest / ('fit.json' if method == 'dualres' and ds != 'mcc5' else 'TRAIN.json')
            assert train.exists(), train
            jobs.append(dict(dataset=ds, method=method, kind=kind, fold=fold, index=idx, record_id=spec['records'][idx]['id'], checkpoint=cp.relative_to(ROOT).as_posix(), checkpoint_sha256=digest(cp), training=train.relative_to(ROOT).as_posix(), roles=roles.relative_to(ROOT).as_posix(), roles_sha256=digest(roles)))
    files = list(B.glob('*.py')) + list(B.glob('*.md'))
    write(B / 'PLAN.json', dict(jobs=jobs, hashes={p.relative_to(ROOT).as_posix(): digest(p) for p in files}, gpu_uuid='GPU-1e51d051-903c-37c2-609a-aeb895535c75', cpu_threads=2))
    print('FROZEN', len(jobs), 'inference-only cells')
if __name__ == '__main__':
    main()
