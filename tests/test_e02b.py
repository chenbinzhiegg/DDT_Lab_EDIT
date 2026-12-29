import unittest
import torch
from scripts.np3o.e02b_blocks import Reference, Prior, change


class BatchedEdits(unittest.TestCase):
    def test_indices_match_standalone(self):
        tensor = torch.arange(3*5*10*36).reshape(3,5,10,36)
        reference = Reference(tensor,2)
        prior = Prior(tensor,2)
        steps = torch.tensor([3,0,1,4,2,3])
        for i in range(6):
            self.assertTrue(torch.equal(reference[3,-1,:6][i],tensor[i//2,3,-1,:6]))
            self.assertTrue(torch.equal(prior[steps][i],tensor[i//2,steps[i]]))

    def test_frozen_parameters_and_norm(self):
        s = dict(reference05=torch.zeros(149,10,36),nominal=torch.zeros(150,10,36),
                 heading=torch.zeros(6),landing06=torch.zeros(44),
                 forecast08={52:dict(weights=torch.ones(53,36),bias=0.)})
        self.assertEqual(change(s,{}),0.)
        norm = change(s,dict(multi=[2,.10,.09,-.1,1,2,3,4]))
        self.assertAlmostEqual(norm,149*.01+1500*.09**2+5.3**2+30)
        self.assertEqual(s['reference05'].count_nonzero(),149)
        self.assertEqual(s['nominal'].count_nonzero(),1500)
        self.assertAlmostEqual(s['forecast08'][52]['bias'],-5.3)
        self.assertEqual(s['landing06'][30],4)
