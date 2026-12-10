import unittest
import numpy as np
import torch
from grokking import fourier as f


class FourierTests(unittest.TestCase):
    def test_signals_parseval_inverse_and_symmetry(self):
        p=7
        n=torch.arange(p,dtype=torch.float64)
        for x in (torch.ones(p), torch.sin(2*torch.pi*n/p),
                  torch.cos(4*torch.pi*n/p), torch.cos(2*torch.pi*n/p)+2*torch.sin(4*torch.pi*n/p),
                  torch.randn(p,generator=torch.Generator().manual_seed(4))):
            c=f.transform(x,1)
            self.assertAlmostEqual(float(c.abs().square().sum()),float(x.double().square().sum()),places=10)
            torch.testing.assert_close(f.reconstruct(c,np.ones(p,bool),1),x.double())
            torch.testing.assert_close(c,c[(-torch.arange(p))%p].conj())
            ids,mass=f.pair_bins(c.abs().square())
            self.assertEqual(len(ids),4)
            self.assertAlmostEqual(mass.sum(),float(x.double().square().sum()),places=10)

    def test_arithmetic_support(self):
        p=7
        a,b=np.indices((p,p))
        for x,region in ((np.cos(2*np.pi*(a+b)/p),'sum'),(np.sin(2*np.pi*(a-b)/p),'difference')):
            measured=f.measure(f.transform(x[...,None],2),2)[0]
            self.assertAlmostEqual(measured['regions'][region]['fraction'],1.)
        a,b,c=np.indices((p,p,p))
        measured=f.measure(f.transform(np.cos(2*np.pi*(a+b-c)/p),3),3)[0]
        self.assertAlmostEqual(measured['regions']['task_line']['fraction'],1.)

    def test_zero_entropy_and_known_changes(self):
        result=f.measure(f.transform(torch.zeros(7,2),1),1)[0]
        self.assertIsNone(result['nonconstant']['entropy'])
        n=torch.arange(7,dtype=torch.float64)
        old=f.transform(torch.cos(2*torch.pi*n/7),1)
        new=f.transform(2*torch.cos(2*torch.pi*n/7+.3),1)
        result,_,_=f.temporal(new,old,2,1)
        self.assertAlmostEqual(result['tv'],0.)
        self.assertAlmostEqual(result['velocity'],float(torch.linalg.vector_norm(new-old))/2)
        self.assertAlmostEqual(result['phase_mean_cosine'],np.cos(.3))
        self.assertAlmostEqual(f.distribution([1,1])['effective_count'],2.)
        self.assertAlmostEqual(f.distribution([1,1])['normalized_entropy'],1.)

    def test_reconstruction_rejects_unpaired_mask(self):
        with self.assertRaises(ValueError):
            f.reconstruct(f.transform(torch.ones(7),1),[False,True,False,False,False,False,False],1)

    def test_unequal_spacing_and_even_pairs(self):
        x=f.transform(torch.arange(6,dtype=torch.float64),1)
        ids,masses=f.pair_bins(x.abs().square())
        self.assertEqual(len(ids),4)
        self.assertEqual(ids[-1],(3,))
        result,_,_=f.temporal(2*x,x,4,1,2,1.)
        self.assertAlmostEqual(result['speed_acceleration'],(result['velocity']-1)/3)
        result,_,_=f.temporal(torch.zeros_like(x),torch.zeros_like(x),4,1)
        self.assertIsNone(result['tv'])

    def test_control_task_definitions(self):
        from grokking.algebra_study import task_labels
        inputs=torch.cartesian_prod(torch.arange(7),torch.arange(7))
        torch.testing.assert_close(task_labels(inputs,7,'subtraction',0),(inputs[:,0]-inputs[:,1])%7)
        torch.testing.assert_close(task_labels(inputs,7,'modular_power',0),inputs.square().sum(1)%7)


if __name__=='__main__':
    unittest.main()
