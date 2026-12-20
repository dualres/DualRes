"""Appendix G.2 shared training-duration selection on source recordings."""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from .benchmark import write
from .data import load_manifest, sha256
from .diagnostics import configuration, score

METHODS = ('dualres', 'mambasl')
FOLDS = ('M1', 'M2')
CHECKPOINTS = (50, 100, 200, 300)
SEED = 41


def run_method(args):
    manifest = load_manifest(args.manifest)
    if manifest['study'] != 'source_duration_pilot':
        raise ValueError('Use the Appendix G.2 duration-pilot manifest')
    rows = []
    for fold in FOLDS:
        destination = Path(args.output) / args.method / fold
        run_args = SimpleNamespace(method=args.method, fold=fold,
                                   device=args.device, data_root=args.data_root)
        run, spec = configuration(run_args, args.manifest, destination,
                                  0.0005, 300, CHECKPOINTS)
        for updates in CHECKPOINTS:
            result = score(run, spec, f'model_{updates}.pt', 'validation',
                           f'validation_{updates}')['rows'][0]
            rows.append(dict(updates=updates, **result))
    result = dict(study='source_duration_pilot', method=args.method, seed=SEED,
                  manifest_sha256=sha256(args.manifest), rows=rows)
    write(Path(args.output) / args.method / 'duration_results.json', result)
    return result


def select_duration(output, manifest):
    manifest_hash = sha256(manifest)
    scores = {}
    for method in METHODS:
        path = Path(output) / method / 'duration_results.json'
        result = json.loads(path.read_text())
        expected = dict(study='source_duration_pilot', method=method,
                        seed=SEED, manifest_sha256=manifest_hash)
        if any(result.get(key) != value for key, value in expected.items()):
            raise ValueError(f'Duration-pilot configuration mismatch in {path}')
        for row in result['rows']:
            key = method, row['fold'], row['updates']
            if key in scores:
                raise ValueError(f'Duplicate duration-pilot result: {key}')
            if not all(math.isfinite(row[name]) for name in ('macro_f1', 'nll')):
                raise ValueError('Nonfinite validation score')
            scores[key] = row
    expected_keys = {(method, fold, updates) for method in METHODS
                     for fold in FOLDS for updates in CHECKPOINTS}
    if set(scores) != expected_keys:
        raise ValueError('Need both methods, both folds and all four checkpoints')
    candidates = []
    for updates in CHECKPOINTS:
        rows = [scores[method, fold, updates] for method in METHODS for fold in FOLDS]
        candidates.append(dict(updates=updates,
                               macro_f1=sum(row['macro_f1'] for row in rows) / 4,
                               nll=sum(row['nll'] for row in rows) / 4))
    selected = min(candidates, key=lambda row: (-row['macro_f1'], row['nll'], row['updates']))
    result = dict(study='source_duration_pilot', seed=SEED,
                  manifest_sha256=manifest_hash, candidates=candidates, selected=selected)
    write(Path(output) / 'duration_selection.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('run', 'select'))
    parser.add_argument('--method', choices=METHODS)
    parser.add_argument('--manifest', default='configs/diagnostics/duration_pilot.json')
    parser.add_argument('--data-root')
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.stage == 'select':
        print(json.dumps(select_duration(args.output, args.manifest), indent=2))
        return
    if args.method is None or args.data_root is None:
        parser.error('run requires --method and --data-root')
    if not args.device.startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError('Neural duration-pilot runs require CUDA')
    torch.cuda.set_device(args.device)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(json.dumps(run_method(args), indent=2))


if __name__ == '__main__':
    main()
