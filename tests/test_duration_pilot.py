"""Check G.2 source roles and duration selection without model training."""
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from dualres_ossm import duration_pilot
from dualres_ossm.data import load_manifest, sha256

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'configs/diagnostics/duration_pilot.json'


class DurationPilotTests(unittest.TestCase):
    def test_source_only_roles_and_overlapping_training_windows(self):
        spec = load_manifest(MANIFEST)
        self.assertEqual(spec['unique_labelled_seconds_per_class'], 5.120)
        self.assertEqual(spec['training'], dict(updates=300, learning_rate=.0005,
                         decay=.99, microbatch=4, checkpoint_updates=[50, 100, 200, 300]))
        for fold, mode, severity, condition in [
                ('M1', 'torque_circulation', 'L', '2000rpm_20Nm'),
                ('M2', 'speed_circulation', 'H', '20Nm-2000rpm')]:
            split = spec['folds'][fold]
            self.assertEqual(len(split['support']), 40)
            self.assertEqual(len(split['validation']), 8)
            self.assertEqual(split['evaluation'], split['validation'])
            classes = Counter()
            for entry in split['support']:
                row = spec['records'][entry['record_id']]
                self.assertEqual(row['mode'], mode)
                self.assertNotEqual(row['condition'], condition)
                expected_severity = 'none' if row['fault'] in ('health', 'miss_teeth') else severity
                self.assertEqual(row['severity'], expected_severity)
                self.assertEqual(entry['starts'], [960000, 976384, 992768])
                classes[row['label']] += 1
            self.assertEqual(dict(classes), {label: 5 for label in range(8)})
            for entry in split['validation']:
                row = spec['records'][entry['record_id']]
                self.assertEqual((row['mode'], row['condition']), (mode, condition))
                self.assertEqual(entry['starts'], list(range(0, entry['starts'][-1]+1, 16384)))

    def test_runner_scores_only_validation_at_four_checkpoints(self):
        def fake_configuration(args, manifest, destination, lr, updates, checkpoints):
            self.assertEqual((lr, updates, checkpoints), (.0005, 300, (50, 100, 200, 300)))
            return SimpleNamespace(fold=args.fold), {}

        def fake_score(run, spec, checkpoint, split, tag):
            self.assertEqual(split, 'validation')
            self.assertEqual(checkpoint, 'model_' + tag.split('_')[1] + '.pt')
            return {'rows': [dict(fold=run.fold, macro_f1=.5, nll=.8)]}

        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(manifest=str(MANIFEST), method='dualres',
                                   device='cuda:0', data_root='unused', output=tmp)
            with patch.object(duration_pilot, 'configuration', side_effect=fake_configuration) as config, \
                    patch.object(duration_pilot, 'score', side_effect=fake_score) as score:
                result = duration_pilot.run_method(args)
            self.assertEqual(config.call_count, 2)
            self.assertEqual(score.call_count, 8)
            self.assertEqual(len(result['rows']), 8)

    def write_scores(self, output, seed=41, duplicate=False):
        for method in duration_pilot.METHODS:
            rows = []
            for fold in duration_pilot.FOLDS:
                for updates, f1, nll in [(50, .5, .9), (100, .6, .8),
                                          (200, .6, .7), (300, .6, .7)]:
                    rows.append(dict(fold=fold, updates=updates, macro_f1=f1, nll=nll))
            if duplicate:
                rows.append(rows[0])
            result = dict(study='source_duration_pilot', method=method, seed=seed,
                          manifest_sha256=sha256(MANIFEST), rows=rows)
            dest = Path(output) / method
            dest.mkdir(parents=True)
            (dest / 'duration_results.json').write_text(json.dumps(result))

    def test_shared_selection_uses_all_four_runs_and_both_tie_breakers(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write_scores(tmp)
            result = duration_pilot.select_duration(tmp, MANIFEST)
            self.assertEqual(result['selected']['updates'], 200)
            self.assertAlmostEqual(result['selected']['macro_f1'], .6)
            self.assertAlmostEqual(result['selected']['nll'], .7)

    def test_rejects_wrong_seed_and_duplicate_scores(self):
        for seed, duplicate, message in [(44, False, 'configuration mismatch'),
                                         (41, True, 'Duplicate')]:
            with self.subTest(seed=seed, duplicate=duplicate), tempfile.TemporaryDirectory() as tmp:
                self.write_scores(tmp, seed, duplicate)
                with self.assertRaisesRegex(ValueError, message):
                    duration_pilot.select_duration(tmp, MANIFEST)


if __name__ == '__main__':
    unittest.main()
