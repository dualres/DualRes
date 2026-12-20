import json, tempfile, unittest
from pathlib import Path
import numpy as np
from scipy.io import savemat
from dualres_ossm.prepare import load_native,convert,locate
from dualres_ossm.data import load_manifest

ROOT=Path(__file__).resolve().parents[1]
class PackageTests(unittest.TestCase):
    def test_all_manifests_and_maps(self):
        paths=list((ROOT/'configs/manifests').glob('*.json'))
        self.assertEqual(len(paths),14)
        for p in paths:
            m=load_manifest(p);raw=json.loads((ROOT/'configs/raw'/(m['dataset']+'.json')).read_text())
            self.assertTrue(set(m['records'])<=set(raw['records']))
            for fold in m['folds'].values():
                labels=[m['records'][q['record_id']]['label'] for q in fold['support']]
                self.assertEqual(labels,sorted(labels))
        m=load_manifest(ROOT/'configs/manifests/phm2009.json')
        for fold in m['folds'].values():
            self.assertEqual(len(fold['support']),42)
            self.assertEqual(len(fold['evaluation']),140)
            for q in fold['support']:self.assertEqual(q['starts'],[64000,96768,129536,162304])

    def test_converter_channel_and_ambiguity(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);x=np.arange(4200,dtype=np.float64)
            savemat(root/'H_1_0.mat',{'H_1_0':np.column_stack([x,np.zeros_like(x)])})
            q=dict(channel='H_1_0',native_fs=42000)
            raw=load_native('uored',locate(root,'H_1_0.mat'),q,'H_1_0')
            np.testing.assert_array_equal(raw,x)
            y=convert('uored',raw,q)
            self.assertEqual(y.shape,(6400,));self.assertEqual(y.dtype,np.float32)
            (root/'other').mkdir();savemat(root/'other/H_1_0.mat',{'H_1_0':x})
            with self.assertRaises(ValueError):locate(root,'H_1_0.mat')

if __name__=='__main__':unittest.main()
