import unittest
import torch

from scripts.np3o.e01c import edit


class EditBlocks(unittest.TestCase):
    def test_edits_keep_fault_and_cancel_affine_forecast(self):
        w = torch.arange(108, dtype=torch.float32).reshape(3,36) / 100
        model = dict(weights=w, bias=1.)
        s = dict(reference05=torch.zeros(3,10,36), nominal=torch.zeros(3,10,36),
                 heading=torch.ones(6), landing06=torch.ones(44), forecast08={2:model})
        edit(s, 'OTL')
        normal = torch.zeros(3,36)
        faulty = normal.clone()
        faulty[:,2] += .1
        self.assertAlmostEqual(float((faulty*w).sum())+model['bias'], 1., places=6)
        self.assertTrue(torch.equal(faulty, s['reference05'][:,-1]))
        for gain in (.83,.95):
            # A faulty observation mixed with the shifted prior stays biased.
            torch.testing.assert_close(torch.lerp(s['nominal'][:,-1],faulty,gain), faulty)

    def test_blocks_are_independent(self):
        for block, names in [('O',['reference05']),('T',['nominal','heading']),('L',['landing06'])]:
            s = dict(reference05=torch.zeros(2,10,36),nominal=torch.zeros(2,10,36),
                     heading=torch.ones(6),landing06=torch.ones(44))
            initial = {k:v.clone() for k,v in s.items()}
            edit(dict(s,forecast08={}),block)
            self.assertEqual({k for k in s if not torch.equal(s[k],initial[k])},set(names))

    def test_hold_requires_noise(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from scripts.np3o.e01 import simulate

        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            def fake_run(cmd, **kwargs):
                self.assertEqual(cmd[cmd.index('--isolate')+1], 'noise')
                (out/'hold21002'/'result.json').write_text(
                    '{"seed":21002,"num_envs":64,"corruption":false,"results":{}}')
            with patch('scripts.np3o.e01.subprocess.run', side_effect=fake_run):
                with self.assertRaisesRegex(ValueError, 'Protocol mismatch'):
                    simulate(out, ('base',), [('hold21002',64,21002)])
