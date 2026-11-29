"""OOF fold contract regression; prescribed point losses, zero physical fits."""
import unittest,math
from morphtree.scalable import streaming_loss_regions as regions
class Budget:
    def check(self):pass
    def reserve(self,*a):pass
class Table:
    def __init__(self,x,kind='numeric'):self.x=x;self.width=1;self.kinds=[kind];self.vocab=[set(x)]
    def __len__(self):return len(self.x)
    def column(self,i):return iter(self.x)
def fixture(k):return Table(([-1.]*8+[1.]*8)*k),([.1]*8+[2.]*8)*k,[list(range(16*i,16*i+16)) for i in range(k)]
class FoldContract(unittest.TestCase):
    def test_two_fold_opportunity(self):
        t,p,f=fixture(2);self.assertEqual(regions(t,p,f,Budget()),[dict(feature=0,fold_excess=[1.9,1.9])])
    def test_three_fold_opportunity(self):
        t,p,f=fixture(3);self.assertEqual(regions(t,p,f,Budget()),[dict(feature=0,fold_excess=[1.9,1.9,1.9])])
    def test_incomplete_fold_abstains(self):
        t,p,f=fixture(3);f[-1]=f[-1][:8];self.assertEqual(regions(t,p,f,Budget()),[])
    def test_one_fold_invalid(self):
        t,p,f=fixture(1)
        with self.assertRaises(ValueError):regions(t,p,f,Budget())
    def test_null_abstains(self):
        t,p,f=fixture(3);self.assertEqual(regions(t,[1.]*len(p),f,Budget()),[])
    def test_inversion_abstains(self):
        t,p,f=fixture(3);p[-16:]=list(reversed(p[-16:]));self.assertEqual(regions(t,p,f,Budget()),[])
    def test_missing_and_nominal_contract(self):
        t,p,f=fixture(3);t.x[8]=math.nan;self.assertEqual(regions(t,p,f,Budget()),[])
        t=Table((['A']*8+['B']*8)*3,'categorical');self.assertEqual(len(regions(t,list(reversed(p)),f,Budget())),1)
