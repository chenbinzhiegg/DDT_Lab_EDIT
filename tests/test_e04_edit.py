import unittest
import torch
from scripts.np3o.e04_edit import maps


class Reflection(unittest.TestCase):
    def test_involution(self):
        p,s,a,b = maps()
        for order,sign in ((p,s),(a,b)):
            self.assertTrue(torch.equal(order[order],torch.arange(len(order))))
            self.assertTrue(torch.equal(sign[order]*sign,torch.ones_like(sign)))

    def test_d1h_order(self):
        p,s,a,b = maps()
        self.assertEqual(p[9:17].tolist(),[13,14,15,16,9,10,11,12])
        self.assertEqual(a.tolist(),[4,5,6,7,0,1,2,3])
        self.assertEqual((s[:9]<0).nonzero().flatten().tolist(),[0,2,4,7,8])
        self.assertTrue(torch.equal(p[25:33]-25,a))
        self.assertTrue(torch.equal(s[25:33],b))
