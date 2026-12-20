"""Check preparation of every recording role, including reused output files."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io import savemat

from dualres_ossm import prepare
from dualres_ossm.data import load_manifest, sha256

ROOT = Path(__file__).resolve().parents[1]


class PreparationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.raw = self.root / 'raw'
        self.raw.mkdir()
        self.output = self.root / 'prepared'
        self.manifest_path = self.root / 'manifest.json'
        self.map_path = self.root / 'raw_map.json'
        self.spec = dict(dataset='cwru', sample_rate=64000, window_samples=32768,
                         num_classes=1, records={}, folds={'F1': {}})
        self.mapping = dict(dataset='cwru', records={})
        self.add_record('training', 'support')
        self.add_record('test', 'evaluation')

    def add_record(self, record_id, role=None, samples=32768):
        self.spec['records'][record_id] = dict(file=record_id + '.npy', label=0)
        self.mapping['records'][record_id] = dict(
            source_file=record_id + '.mat', channel='vibration', native_fs=64000)
        signal = np.sin(np.arange(samples, dtype=np.float64) / 10)
        savemat(self.raw / (record_id + '.mat'), {'vibration': signal})
        if role is not None:
            self.spec['folds']['F1'][role] = [dict(record_id=record_id, starts=[0])]

    def run_prepare(self):
        self.manifest_path.write_text(json.dumps(self.spec))
        self.map_path.write_text(json.dumps(self.mapping))
        argv = ['dualres-prepare', '--manifest', str(self.manifest_path),
                '--raw-map', str(self.map_path), '--raw-root', str(self.raw),
                '--output', str(self.output)]
        with patch('sys.argv', argv), contextlib.redirect_stdout(io.StringIO()):
            prepare.main()

    def test_prepares_all_roles_and_reuses_verified_outputs(self):
        for role in ('validation', 'within', 'cross'):
            self.add_record(role + '_only', role)
        self.add_record('unused')
        self.run_prepare()
        expected = {'training', 'test', 'validation_only', 'within_only', 'cross_only'}
        paths = list(self.output.glob('*.npy'))
        self.assertEqual({path.stem for path in paths}, expected)
        hashes = {path.name: sha256(path) for path in paths}
        self.run_prepare()
        self.assertEqual({path.name: sha256(path) for path in paths}, hashes)
        report = json.loads((self.output / 'cwru_preparation.json').read_text())
        self.assertEqual(set(report['records']), expected)

    def test_rejects_short_new_recordings_in_each_additional_role(self):
        for role in ('validation', 'within', 'cross'):
            with self.subTest(role=role):
                self.spec['folds']['F1'].pop('validation', None)
                self.spec['folds']['F1'].pop('within', None)
                self.spec['folds']['F1'].pop('cross', None)
                record_id = role + '_short'
                self.add_record(record_id, role, samples=32767)
                with self.assertRaisesRegex(ValueError, 'Recording too short: ' + record_id):
                    self.run_prepare()
                self.assertFalse((self.output / (record_id + '.npy')).exists())

    def test_checks_longest_window_across_roles_before_saving(self):
        self.spec['folds']['F1']['within'] = [dict(record_id='test', starts=[128])]
        with self.assertRaisesRegex(ValueError, 'Recording too short: test'):
            self.run_prepare()
        self.assertFalse((self.output / 'test.npy').exists())

    def test_reused_recordings_must_cover_new_window_requirements(self):
        self.run_prepare()
        for role in ('validation', 'within', 'cross'):
            with self.subTest(role=role):
                self.spec['folds']['F1'].pop('validation', None)
                self.spec['folds']['F1'].pop('within', None)
                self.spec['folds']['F1'].pop('cross', None)
                self.spec['folds']['F1'][role] = [dict(record_id='test', starts=[128])]
                with self.assertRaisesRegex(ValueError, 'Recording too short: test'):
                    self.run_prepare()

    def test_reused_recordings_still_require_matching_hashes(self):
        self.run_prepare()
        np.save(self.output / 'test.npy', np.zeros(32768, dtype=np.float32))
        with self.assertRaisesRegex(FileExistsError, 'Unverified existing output'):
            self.run_prepare()

    def test_packaged_manifests_cover_every_role_and_window(self):
        manifests = []
        for folder in ('manifests', 'allocations', 'diagnostics'):
            manifests.extend((ROOT / 'configs' / folder).glob('*.json'))
        self.assertEqual(len(manifests), 22)
        for path in manifests:
            with self.subTest(manifest=path.name):
                spec = load_manifest(path)
                expected = {}
                original = set()
                for fold in spec['folds'].values():
                    for role, entries in fold.items():
                        for entry in entries:
                            record_id = entry['record_id']
                            required = max(entry['starts']) + spec['window_samples']
                            expected[record_id] = max(expected.get(record_id, 0), required)
                            if role in ('support', 'evaluation'):
                                original.add(record_id)
                self.assertEqual(prepare.recording_requirements(spec), expected)
                added = set(expected) - original
                if path.stem.startswith('motion_'):
                    self.assertEqual(len(added), 36)
                else:
                    self.assertEqual(added, set())


if __name__ == '__main__':
    unittest.main()
