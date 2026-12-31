"""Finite synthetic checks, independent of the training data and of any performance claim."""
import numpy as np
import torch
from admission import TeacherKnowledge, TeacherMetadata
from niabd import NIABDConfig, NeuroInspiredAdaptiveBackdoorDefense
from vcaa_contribution import solve_contributions

def test_post_purification_certificate_with_fixed_divergence_and_freshness():
    rng=np.random.default_rng(37)
    u=rng.uniform(.04,.83,(8,64))
    v=u*rng.uniform(.94,1.06,u.shape)
    d=rng.uniform(.01,.15,8)
    f=rng.uniform(.1,1,8)
    lag=np.arange(8)%2
    a=solve_contributions(u,d,f,lag)
    b=solve_contributions(v,d,f,lag)
    def objective(w):
        return -np.log(w@v).mean()+.25*w@d+.1*w@np.log(w/(f/f.sum()))
    post_gap=objective(a.weights)-objective(b.weights)
    bound=a.diagnostics["vcaa_opt_gap"]+np.ptp(np.log(v/u),axis=0).mean()
    assert -1.1e-7<=post_gap<=bound+1.e-9
    proportional=u*rng.uniform(.88,1.02,(1,u.shape[1]))
    p=solve_contributions(proportional,d,f,lag)
    np.testing.assert_allclose(p.weights,a.weights,atol=1.e-7)

def test_actual_niabd_bounds_and_unaffected_logit_differences():
    g=torch.Generator().manual_seed(17)
    x=.02*torch.randn((20,80,10),generator=g)
    ctl=NeuroInspiredAdaptiveBackdoorDefense(NIABDConfig(warmup_rounds=5,recovery_memory_lr=.02))
    changed=False
    for t in range(1,13):
        z=x.clone()
        if t>5:
            z[0,7,2]+=25.
            z[0,7,3]-=25.
        teachers=[TeacherKnowledge(metadata=TeacherMetadata(client_id=i,model_round=t,
                    generated_at_s=float(t)),logits=row.clone()) for i,row in enumerate(z)]
        prev=ctl.snapshot_state()
        res=ctl.purify(teacher_knowledge=teachers,student_logits=torch.zeros_like(x[0]),
                proxy_labels=torch.zeros(80,dtype=torch.long),current_round=t)
        if t>5:
            out=res.purified_knowledge[0].logits
            if res.records[0].mean_suppression>0:
                changed=True
                assert abs((out[7,0]-out[7,1])-(z[0,7,0]-z[0,7,1]))<1.e-5
        if t>1 and prev["trusted_mean"] is not None:
            var=prev["trusted_variance"]
            assert ((ctl.trusted_mean-prev["trusted_mean"]).abs()<=.02*3*var.sqrt()+1.e-6).all()
            assert (ctl.trusted_variance>=.01-1.e-6).all()
            assert (ctl.trusted_variance<=(1+.02*8)*var+1.e-6).all()
            assert (ctl.thresholds>=.5).all() and (ctl.thresholds<=6).all()
            assert (ctl.thresholds-prev["thresholds"]).abs().max()<=.01*.05+1.e-6
    assert changed

def test_centered_quadratic_error_bound_and_strict_improvement():
    g=np.random.default_rng(31)
    def center(a):
        return a-a.mean(-1,keepdims=True)
    truth=center(g.normal(size=(40,10)))
    e=center(g.normal(size=truth.shape))
    d=.2*e
    w=np.exp(-g.uniform(.15,2,size=truth.shape)**2/2)
    purified=center(w*(truth+e)+(1-w)*(truth+d))
    bound=(e**2).sum()-((1-w)*(e**2-d**2)).sum()
    assert ((purified-truth)**2).sum()<=bound+1.e-8<(e**2).sum()
