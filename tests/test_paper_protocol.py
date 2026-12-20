"""Check the published seed schedule and fixed-duration allocations without training."""
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from dualres_ossm import diagnostics
from dualres_ossm.data import load_manifest

ROOT = Path(__file__).resolve().parents[1]


class PaperProtocolTests(unittest.TestCase):
    def test_completed_diagnostic_reuses_paper_seed_and_rejects_old_seed(self):
        args = SimpleNamespace(method='dualres', fold='M1', device='cuda:0', data_root='unused')
        manifest = ROOT / 'configs/diagnostics/tuning_primary.json'
        for seed, accepted in [(41, True), (44, False)]:
            with self.subTest(seed=seed), tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp)
                (dest / 'M1').mkdir()
                (dest / 'M1/training.json').write_text(json.dumps(dict(method='dualres', seed=seed)))
                with patch.object(diagnostics, 'fit', side_effect=AssertionError('Training is forbidden')):
                    if accepted:
                        run, spec = diagnostics.configuration(args, manifest, dest, .0005, 300)
                        self.assertEqual(run.seed, 41)
                        self.assertEqual(list(spec['folds']), ['M1'])
                    else:
                        with self.assertRaisesRegex(ValueError, 'different method or seed'):
                            diagnostics.configuration(args, manifest, dest, .0005, 300)

    def test_final_cache_cannot_return_old_seed_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / 'tuning/dualres/M1/primary'
            dest.mkdir(parents=True)
            (dest / 'results.json').write_text(json.dumps(dict(
                study='tuning', method='dualres', fold='M1', budget='primary', seed=44)))
            argv = ['dualres-diagnostic', '--study', 'tuning', '--method', 'dualres',
                    '--fold', 'M1', '--budget', 'primary', '--data-root', 'unused', '--output', tmp]
            with patch('sys.argv', argv), patch.object(diagnostics.torch.cuda, 'is_available', return_value=True), \
                    patch.object(diagnostics.torch.cuda, 'set_device'), \
                    patch.object(diagnostics, 'tuning', side_effect=AssertionError('Training is forbidden')):
                with self.assertRaisesRegex(ValueError, 'different configuration or seed'):
                    diagnostics.main()

    def test_paper_studies_have_complete_job_coverage(self):
        plan = json.loads((ROOT / 'configs/experiments.json').read_text())
        jobs = {(j['manifest'], j['method'], j['seed']) for j in plan['jobs']}
        self.assertEqual(len(jobs), len(plan['jobs']))
        self.assertEqual(plan['diagnostics']['seed'], 41)
        required = []
        for allocation in ['r1_w4', 'r2_w4', 'r3_w4', 'r4_w4', 'r6_w4', 'r6_w8', 'r6_w12']:
            required.extend((f'configs/manifests/mcc5_{allocation}.json', m, s)
                            for m in ['dualres', 'mscresnet', 'minirocket'] for s in range(41, 46))
        neural = ['dualres','mambasl','patchtst','itransformer','crossformer','medformer',
                  'moderntcn','tscmamba','mscresnet','tfn_sttf','minirocket']
        required.extend(('configs/manifests/mcc5_r6_w4.json', m, s) for m in neural for s in range(41,46))
        required.extend(('configs/manifests/phm2009.json', m, s)
                        for m in ['dualres','mambasl','minirocket'] for s in range(41,46))
        required.extend((f'configs/allocations/mcc5_{a}.json', m, s)
                        for a in ['r1_w12','r6_w2'] for m in ['dualres','mscresnet'] for s in range(41,46))
        self.assertEqual(sorted(set(required)-jobs), [])

    def test_allocations_preserve_recording_roles_and_labelled_duration(self):
        for count, windows in [(1,12),(6,2)]:
            path = ROOT / f'configs/allocations/mcc5_r{count}_w{windows}.json'
            self.assertTrue(path.is_file(), str(path))
            manifest = load_manifest(path)
            base = load_manifest(ROOT / f'configs/manifests/mcc5_r{count}_w4.json')
            self.assertEqual(manifest['unique_labelled_seconds_per_class'], 6.144)
            self.assertEqual(manifest['records'], base['records'])
            for fold in ['M1','M2']:
                support = manifest['folds'][fold]['support']
                self.assertEqual(manifest['folds'][fold]['evaluation'], base['folds'][fold]['evaluation'])
                self.assertEqual([r['record_id'] for r in support],
                                 [r['record_id'] for r in base['folds'][fold]['support']])
                labels = Counter()
                for entry in support:
                    self.assertEqual(entry['starts'][0], 960000)
                    self.assertEqual(len(entry['starts']), windows)
                    self.assertEqual([b-a for a,b in zip(entry['starts'],entry['starts'][1:])],
                                     [32768]*(windows-1))
                    labels[manifest['records'][entry['record_id']]['label']] += len(entry['starts'])
                self.assertEqual(dict(labels), {i:12 for i in range(8)})

    def test_figure7_has_five_seeds_at_every_budget(self):
        plan = json.loads((ROOT / 'configs/experiments.json').read_text())
        methods = ['dualres', 'mambasl', 'tscmamba', 'medformer', 'moderntcn',
                   'patchtst', 'itransformer', 'crossformer', 'mscresnet',
                   'tfn_sttf', 'minirocket']
        allocations = ['r1_w4', 'r2_w4', 'r3_w4', 'r4_w4', 'r6_w4', 'r6_w8', 'r6_w12']
        for allocation in allocations:
            manifest = f'configs/manifests/mcc5_{allocation}.json'
            for method in methods + ['spectral_svm']:
                with self.subTest(manifest=manifest, method=method):
                    seeds = sorted(job['seed'] for job in plan['jobs']
                                   if job['manifest'] == manifest and job['method'] == method)
                    expected = [41] if method == 'spectral_svm' else list(range(41, 46))
                    self.assertEqual(seeds, expected)


if __name__ == '__main__':
    unittest.main()
