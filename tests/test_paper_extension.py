import json, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
import torch
import numpy as np
from paper_experiments.variants import vcaa_policy, update_unprotected_memory
from paper_experiments.aggregation import fedtgd_inspired_probabilities, dbscan_components
from paper_experiments.run_matrix import matrix,expand,shell_array,read_rounds
from paper_experiments.collect import stats,center,find_malicious,snapshots
from build_full_zip import replace_once
ROOT=Path(__file__).resolve().parents[1]
class Tests(unittest.TestCase):
 def test_matrix(self):
    p=json.loads((ROOT/'paper_protocol.json').read_text());self.assertEqual(len(matrix(p,expand(['p0']))),90);self.assertEqual(len(matrix(p,expand(['p1']))),147);self.assertEqual(len(matrix(p,expand(['all']))),237);self.assertEqual(len(matrix(p,expand(['p1_tgd']))),84)
 def test_array(self):
    self.assertEqual(shell_array('VCAA_ARGS=(\n --a 1 # hi\n --b "hello"\n)\n','VCAA_ARGS'),['--a','1','--b','hello'])
 def test_gate(self):
    v=dict(version_lag=1,freshness_score=.3);c=SimpleNamespace(version_weight=.5);self.assertEqual(vcaa_policy('current-only',v,True,'',.2,.8,1,c)[0],False);self.assertEqual(vcaa_policy('uniform',v,False,'low',0,.8,1,c)[2],1);self.assertAlmostEqual(vcaa_policy('freshness-only',v,False,'low',0,.8,1,c)[2],.3);self.assertAlmostEqual(vcaa_policy('content-only',v,True,'',.2,.8,1,c)[2],.9)
 def test_dbscan(self):
    d=torch.tensor([[0.,.1,.9],[.1,0.,.9],[.9,.9,0.]]);self.assertEqual(dbscan_components(d,.2,2),[0,0,-1])
 def test_aggregate(self):
    z=torch.tensor([[2.,0.,-2.],[3.,0.,-1.]]);a=[z,z+.02,z-.01,-z];q=fedtgd_inspired_probabilities(a,temperature=2);self.assertTrue(torch.allclose(q.sum(-1),torch.ones(2)));self.assertTrue(torch.allclose(q,torch.softmax(z/2,-1),atol=1e-5));self.assertTrue(torch.allclose(q,fedtgd_inspired_probabilities([x+13 for x in a],temperature=2),atol=1e-5))
 def test_memory(self):
    c=SimpleNamespace(_phase='SUSPICIOUS',RECOVERY='RECOVERY',config=SimpleNamespace(recovery_memory_lr=.1,effective_normal_memory_lr=.2,minimum_standard_deviation=.1),_trusted_mean=torch.zeros(2,3),_trusted_variance=torch.ones(2,3),_observation_count=0,_eligible_teacher_observations=0,_memory_update_rounds=0);c._robust_center_variance=lambda x:(x.median(0).values,torch.ones(2,3));c._set_memory=lambda m,v:(setattr(c,'_trusted_mean',m),setattr(c,'_trusted_variance',v));self.assertTrue(update_unprotected_memory(c,torch.ones(3,2,3)));self.assertTrue(torch.allclose(c._trusted_mean,torch.full((2,3),.2)));self.assertEqual(c._observation_count,6)
 def test_stats(self):
    s=stats([1.,3.,None]);self.assertEqual(s['n'],2);self.assertEqual(s['mean'],2);self.assertAlmostEqual(s['sd'],2**.5);self.assertEqual(find_malicious({'malicious_client_ids':[1,3]}),{1,3})
 def test_snapshot(self):
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp);(path/'paper_snapshots').mkdir();x=np.array([[[1.,-1.]],[[1.,-1.]],[[-1.,1.]]]);np.savez(path/'paper_snapshots/round_0002.npz',ref_ids=np.array([0,1,2]),ref_logits=x,action_ids=np.array([2]),action_raw=x[2:],purified_ids=np.array([2]),action_purified=x[:1],memory_before=x[0],memory_after=x[0],labels=np.array([0]));r,t=snapshots(path,{'seed':2},{2},{'attack_start_round':2,'attack_end_round':3});self.assertTrue(r[0]['strict_benign_majority']);self.assertEqual(t[0]['purified_rmse'],0);self.assertEqual(t[0]['raw_proxy_ta'],0);self.assertEqual(t[0]['purified_proxy_ta'],1)
 def test_anchor(self):
    self.assertEqual(replace_once('abc','b','X','file'),'aXc');self.assertRaises(RuntimeError,replace_once,'bb','b','x','file')
if __name__=='__main__':unittest.main()
