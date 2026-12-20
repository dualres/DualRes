"""Aggregate completed benchmark runs after averaging folds within each seed."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .benchmark import write


def summarize(paths):
    groups = defaultdict(list)
    diagnostic_groups = defaultdict(dict)
    identities = set()
    for path in paths:
        result = json.loads(path.read_text())
        if result.get('study') in ('tuning','motion'):
            key = result['study'], result['method'], result['budget'], result['seed']
            fold = result['fold']
            if fold in diagnostic_groups[key]:
                raise ValueError(f'Duplicate diagnostic fold at {path}')
            diagnostic_groups[key][fold] = result
            continue
        if 'method' not in result or 'rows' not in result:
            continue
        fold = result['rows'][0]['fold']
        metadata = json.loads((path.parent / fold / 'training.json').read_text())
        manifest = metadata['manifest_sha256']
        identity = manifest, result['method'], metadata['seed']
        if identity in identities:
            raise ValueError(f'Duplicate manifest/method/seed result at {path}')
        identities.add(identity)
        values = {metric: float(np.mean([row[metric] for row in result['rows']])) * 100
                  for metric in ('macro_f1', 'accuracy')}
        groups[(manifest, result['method'])].append(dict(
            seed=metadata['seed'], source_file=str(path),
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **values))
    output = []
    for (manifest, method), rows in sorted(groups.items()):
        statistics = {}
        for metric in ('macro_f1', 'accuracy'):
            values = [row[metric] for row in rows]
            statistics[metric] = dict(mean=float(np.mean(values)),
                                      sd=float(np.std(values, ddof=1)) if len(values)>1 else None)
        output.append(dict(manifest_sha256=manifest, method=method,
                           seeds=sorted(row['seed'] for row in rows),
                           statistics=statistics, individual=rows))
    paired = []
    for (manifest, method), rows in sorted(groups.items()):
        if method not in ('short_only','long_only','no_rotation','no_jitter','dual_mamba'):
            continue
        full = {row['seed']:row['macro_f1'] for row in groups.get((manifest,'dualres'),[])}
        differences = [full[row['seed']]-row['macro_f1'] for row in rows if row['seed'] in full]
        if differences:
            paired.append(dict(manifest_sha256=manifest, control=method, pairs=len(differences),
                               mean=float(np.mean(differences)),
                               sd=float(np.std(differences,ddof=1)) if len(differences)>1 else None))
    diagnostics = []
    for (study, method, budget, seed), folds in sorted(diagnostic_groups.items()):
        comparisons = ('baseline','tuned') if study=='tuning' else ('within','cross')
        means = {name:{metric:float(np.mean([row[name][metric] for row in folds.values()]))*100
                       for metric in ('macro_f1','accuracy')} for name in comparisons}
        diagnostics.append(dict(study=study, method=method, budget=budget, seed=seed,
                                fold_count=len(folds), folds=folds, means=means))
    return dict(units='percent', aggregation='Mean of folds per seed, then mean and sample SD of seeds',
                summary=output, paired_macro_f1=paired, diagnostics=diagnostics)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input-root',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    write(Path(args.output),summarize(sorted(Path(args.input_root).rglob('results.json'))))


if __name__=='__main__':
    main()
