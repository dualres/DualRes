import json
import tempfile
import unittest
from pathlib import Path
import torch
from dualres_ossm import DualResOSSM
from dualres_ossm.data import normalize, load_manifest, resample_recording

torch.set_num_threads(1)

class CoreTests(unittest.TestCase):
    def test_invalid_sampling_rate(self):
        for rate in [0, -1, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                resample_recording([0., 1., 0.], rate)

    def test_shapes_counts_and_alignment(self):
        m=DualResOSSM(8,backend='reference').eval()
        self.assertEqual(sum(p.numel() for p in m.parameters()),40048)
        x=normalize(torch.arange(32768,dtype=torch.float32)[None])
        short,long=m.spectral_tokens(x)
        self.assertEqual(tuple(short.shape),(1,249,129))
        self.assertEqual(tuple(long.shape),(1,249,513))
        direct=torch.fft.rfft(x.unfold(-1,256,128)*m.hann256,dim=-1).abs().log1p()[:,3:252]
        torch.testing.assert_close(short,direct)
        torch.testing.assert_close(torch.arange(3,252)*128+128,torch.arange(249)*128+512)
        self.assertEqual(tuple(m(x).shape),(1,8))

    def test_zero_write_and_gradients(self):
        m=DualResOSSM(3,backend='reference').eval()
        e=torch.linspace(-1,1,4*64).reshape(1,4,64).requires_grad_()
        u,d,w,b,c=m.coefficients(e)
        zero=m.reference_scan(u,d,w,torch.zeros_like(b),c)
        torch.testing.assert_close(zero,torch.zeros_like(zero),atol=0,rtol=0)
        y=m.reference_scan(u,d,w,b,c);y.square().sum().backward()
        self.assertTrue(torch.isfinite(e.grad).all())
        self.assertGreater(e.grad.abs().sum().item(),0)

    def test_checkpoint_and_seed(self):
        a=DualResOSSM(4,backend='reference');b=DualResOSSM(4,backend='reference')
        for k,v in a.state_dict().items():torch.testing.assert_close(v,b.state_dict()[k],atol=0,rtol=0)
        c=DualResOSSM(4,seed=42,backend='reference')
        self.assertFalse(torch.equal(a.u.weight,c.u.weight))
        c.load_state_dict(a.state_dict())
        for k,v in a.state_dict().items():torch.testing.assert_close(v,c.state_dict()[k],atol=0,rtol=0)

    def test_manifest_rejects_overlap(self):
        manifest={'sample_rate':64000,'window_samples':32768,'num_classes':2,
          'records':{'a':{'label':0},'b':{'label':1}},
          'folds':{'A':{'support':[{'record_id':'a','starts':[0]},{'record_id':'b','starts':[0]}],
                        'evaluation':[{'record_id':'a','starts':[0]}]}}}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'manifest.json';p.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'Recording overlap'):load_manifest(p)

if __name__=='__main__':unittest.main()
