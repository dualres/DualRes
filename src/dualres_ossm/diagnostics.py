"""MCC5 source-validation selection and matched-motion experiments."""
import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from .benchmark import evaluate, fit, write
from .data import load_manifest

MODELS = ('dualres', 'mambasl', 'patchtst', 'itransformer', 'mscresnet')
SEED = 41


def configuration(args, manifest, destination, lr, updates, checkpoints=()):
    spec = load_manifest(manifest)
    spec['folds'] = {args.fold: copy.deepcopy(spec['folds'][args.fold])}
    spec['training'].update(learning_rate=lr, updates=updates,
                            checkpoint_updates=list(checkpoints))
    destination.mkdir(parents=True, exist_ok=True)
    stored_manifest = destination / 'manifest.json'
    if stored_manifest.exists() and json.loads(stored_manifest.read_text()) != spec:
        raise ValueError(f'Existing configuration differs in {destination}')
    write(stored_manifest, spec)
    run = SimpleNamespace(method=args.method, seed=SEED, device=args.device,
                          data_root=args.data_root, output=str(destination),
                          manifest=str(stored_manifest))
    completed = destination / args.fold / 'training.json'
    if not completed.exists():
        fit(run, spec)
    else:
        metadata = json.loads(completed.read_text())
        if metadata['method'] != args.method or metadata['seed'] != SEED:
            raise ValueError('Completed run has a different method or seed')
    return run, spec


def score(run, spec, checkpoint, split, name):
    result = Path(run.output) / f'{name}.json'
    if result.exists():
        return json.loads(result.read_text())
    return evaluate(run, spec, checkpoint_name=checkpoint,
                    evaluation_split=split, result_tag=name)


def tuning(args, destination):
    manifest = Path(args.config_root) / f'tuning_{args.budget}.json'
    candidates = []
    runs = {}
    for lr in (0.0001, 0.0005, 0.001):
        run, spec = configuration(args, manifest, destination / f'lr{lr:g}',
                                  lr, 600, (300, 600))
        runs[lr] = run, spec
        for updates in (300, 600):
            result = score(run, spec, f'model_{updates}.pt', 'validation',
                           f'validation_{updates}')['rows'][0]
            candidates.append(dict(lr=lr, updates=updates, **result))
    selected = min(candidates, key=lambda row: (-row['macro_f1'], row['nll'],
                                                row['updates'], abs(row['lr']-0.0005)))
    write(destination / 'selection.json', dict(candidates=candidates, selected=selected))
    if args.budget == 'primary':
        baseline_run, baseline_spec = runs[0.0005]
        selected_run, selected_spec = runs[selected['lr']]
        baseline_checkpoint = 'model_300.pt'
        selected_checkpoint = f"model_{selected['updates']}.pt"
    else:
        full_manifest = Path(args.config_root) / 'tuning_full.json'
        baseline_updates = selected['updates'] if selected['lr'] == 0.0005 else 300
        baseline_run, baseline_spec = configuration(
            args, full_manifest, destination / 'baseline_full', 0.0005,
            baseline_updates, (300,))
        baseline_checkpoint = 'model_300.pt'
        if selected['lr'] == 0.0005:
            selected_run, selected_spec = baseline_run, baseline_spec
        else:
            selected_run, selected_spec = configuration(
                args, full_manifest, destination / 'selected_full',
                selected['lr'], selected['updates'])
        selected_checkpoint = 'model.pt'
    baseline = score(baseline_run, baseline_spec, baseline_checkpoint,
                     'evaluation', 'baseline_target')['rows'][0]
    chosen = score(selected_run, selected_spec, selected_checkpoint,
                   'evaluation', 'selected_target')['rows'][0]
    return dict(selected=selected, baseline=baseline, tuned=chosen)


def motion(args, destination):
    manifest = Path(args.config_root) / f'motion_{args.budget}.json'
    run, spec = configuration(args, manifest, destination / 'training', 0.0005, 300)
    return {split: score(run, spec, 'model.pt', split, split)['rows'][0]
            for split in ('within', 'cross')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', choices=('tuning', 'motion'), required=True)
    parser.add_argument('--method', choices=MODELS, required=True)
    parser.add_argument('--fold', choices=('M1', 'M2'), required=True)
    parser.add_argument('--budget', choices=('primary', 'largest'), required=True)
    parser.add_argument('--config-root', default='configs/diagnostics')
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if not args.device.startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError('Neural diagnostics require CUDA')
    torch.cuda.set_device(args.device)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    destination = Path(args.output) / args.study / args.method / args.fold / args.budget
    destination.mkdir(parents=True, exist_ok=True)
    final = destination / 'results.json'
    if final.exists():
        metadata = json.loads(final.read_text())
        expected = dict(study=args.study, method=args.method, fold=args.fold,
                        budget=args.budget, seed=SEED)
        if any(metadata.get(key) != value for key, value in expected.items()):
            raise ValueError('Completed diagnostic has a different configuration or seed')
        print(final.read_text())
        return
    result = (tuning if args.study == 'tuning' else motion)(args, destination)
    write(final, dict(study=args.study, method=args.method, fold=args.fold,
                      budget=args.budget, seed=SEED, **result))


if __name__ == '__main__':
    main()
