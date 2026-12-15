import math
import numpy as np
import pytest
import torch
from dataclasses import replace

from admission import TeacherKnowledge, TeacherMetadata
from vcaa import VCAAConfig, VersionContentAwareAdmission, VCAA_ALGORITHM_VERSION
from vcaa_contribution import solve_contributions, OPT_ALGORITHM_VERSION
from federated_runtime import _validate_decision, _decision_metrics
from federated_server import FederatedServer


def solve(a, f, lag, **kwargs):
    return solve_contributions(np.asarray(a), np.zeros(len(f)), np.asarray(f), np.asarray(lag), **kwargs)


def test_identical_predictions_give_exact_kl_projection_and_budget():
    result = solve([[.6,.8]] * 3, [1,.5,.5], [0,1,1], budget=.25)
    np.testing.assert_allclose(result.weights, [.75,.125,.125], atol=1e-9)
    assert result.diagnostics['vcaa_opt_budget_active']
    assert result.diagnostics['vcaa_opt_gap'] <= 1e-7
    assert not result.diagnostics['vcaa_opt_budget_relaxed']
    unbounded = solve([[.6,.8]] * 3, [1,.5,.5], [0,1,1], mode='opt')
    np.testing.assert_allclose(unbounded.weights,[.5,.25,.25],atol=1e-9)


def test_zero_budget_all_stale_single_teacher_and_general_lags():
    a = [[.8,.6],[.9,.7],[.9,.9]]
    r = solve(a,[1,.5,.5],[0,1,1],budget=0)
    np.testing.assert_array_equal(r.weights,[1,0,0])
    r = solve(a,[1,.5,.5],[1,1,1],budget=.25)
    assert r.diagnostics['vcaa_opt_budget_relaxed']
    assert r.diagnostics['vcaa_opt_budget_effective'] == 1
    assert r.diagnostics['vcaa_opt_weighted_lag'] == pytest.approx(1)
    r = solve([[.5]], [.1], [1], budget=.25)
    np.testing.assert_array_equal(r.weights,[1])
    r = solve(a,[1,.5,.5],[0,1,2],budget=.25)
    assert r.weights @ np.array([0,1,2]) <= .25+1e-9
    assert r.diagnostics['vcaa_opt_gap'] <= 1e-7


def test_proxy_and_jsd_and_kl_are_all_in_exact_objective():
    a=np.array([[.6,.8],[.95,.95],[.2,.4]])
    d=np.array([.03,.15,.22]); f=np.array([1,.5,.75]); lag=np.array([0,1,0])
    r=solve_contributions(a,d,f,lag,budget=.25)
    w=r.weights; prior=f/f.sum()
    expected=-np.log(w@a).mean()+.25*(w@d)+.1*sum(x*math.log(x/p) for x,p in zip(w,prior) if x>0)
    assert r.diagnostics['vcaa_opt_objective']==pytest.approx(expected,abs=1e-10)
    assert r.diagnostics['vcaa_opt_objective']<=r.diagnostics['vcaa_opt_initial_objective']+1e-10
    # Enumerate feasible points: reported primal-dual gap bounds suboptimality.
    for x in np.linspace(0,1,41):
        for y in np.linspace(0,min(.25,1-x),21):
            v=np.array([x,y,1-x-y]); val=-np.log(v@a).mean()+.25*(v@d)+.1*sum(q*math.log(q/p) for q,p in zip(v,prior) if q>0)
            assert expected <= val + 1e-7


def test_zero_kl_ablation_and_invalid_inputs():
    r=solve([[.3,.4],[.8,.9]],[1,1],[0,1],budget=.25,lambda_f=0)
    np.testing.assert_allclose(r.weights,[.75,.25],atol=1e-8)
    with pytest.raises(ValueError): solve([[float('nan')],[.7]],[1,1],[0,1])
    with pytest.raises(RuntimeError): solve([[.3,.7],[.8,.9]],[1,1],[0,0],max_iter=1,tol=1e-16)


@pytest.mark.parametrize('budget',[0,.25,1])
def test_controller_preserves_admission_and_feeds_exact_weights(budget):
    labels=torch.tensor([0,1,0,1]); student=torch.zeros(4,2)
    logits=[torch.tensor([[2.,0.],[0.,2.],[2.,0.],[0.,2.]]),
            torch.tensor([[4.,0.],[0.,4.],[4.,0.],[0.,4.]]),
            torch.tensor([[9.,0.],[0.,9.],[9.,0.],[0.,9.]])]
    knowledge=[TeacherKnowledge(TeacherMetadata(42,2,99.,source_round=2),logits[0]),
               TeacherKnowledge(TeacherMetadata(9,1,99.,source_round=1),logits[1]),
               TeacherKnowledge(TeacherMetadata(77,0,99.,source_round=0),logits[2])]
    base=VCAAConfig(age_scale_mode='fixed',age_half_life_s=10.,max_knowledge_age_s=20.)
    old=VersionContentAwareAdmission(base,clock=lambda:100.)
    new=VersionContentAwareAdmission(replace(base,contribution_mode='opt-budget',contribution_budget=budget,contribution_temperature=2.),clock=lambda:100.)
    kw=dict(teacher_knowledge=knowledge,student_logits=student,proxy_labels=labels,current_round=2)
    orig=old.evaluate(**kw); decision=new.evaluate(**kw)
    assert orig.algorithm_version==VCAA_ALGORITHM_VERSION
    assert decision.algorithm_version==OPT_ALGORITHM_VERSION
    assert orig.admitted_client_ids==decision.admitted_client_ids==(42,9)
    assert orig.freshness_valid_client_ids==decision.freshness_valid_client_ids==(42,9)
    assert new.snapshot_state()['history']==old.snapshot_state()['history']
    assert decision.normalized_aggregation_weights[9]<=budget+1e-9
    assert decision.normalized_aggregation_weights[42]+decision.normalized_aggregation_weights[9]==pytest.approx(1)
    _validate_decision(decision,[42,9,77])
    assert not decision.vcaa_threshold_used_for_weighting
    # Same ID->weight interface as both actual runtimes; compare numerical target.
    ids=list(reversed(decision.admitted_client_ids))
    target=FederatedServer.aggregate_admitted_probabilities({x.metadata.client_id:x for x in knowledge},ids,temperature=2.,weights=[decision.aggregation_weights[i] for i in ids])
    expected=sum(decision.normalized_aggregation_weights[x.metadata.client_id]*torch.softmax(x.logits/2.,dim=1) for x in knowledge[:2])
    torch.testing.assert_close(target,expected)
    assert _decision_metrics(decision,num_clients=3)['contribution_diagnostics']['vcaa_opt_status']=='converged'


def test_empty_actions_do_not_invent_teachers():
    controller=VersionContentAwareAdmission(VCAAConfig(contribution_mode='opt-budget'),clock=lambda:100.)
    kw=dict(student_logits=torch.zeros(2,2),proxy_labels=torch.tensor([0,1]),current_round=4)
    d=controller.evaluate(teacher_knowledge=[],**kw)
    assert not d.admitted_client_ids and d.contribution_diagnostics['vcaa_opt_status']=='empty_candidate_set'
    d=controller.evaluate(teacher_knowledge=[TeacherKnowledge(TeacherMetadata(1,1,100.),torch.zeros(2,2))],**kw)
    assert not d.admitted_client_ids and d.contribution_diagnostics['vcaa_opt_status']=='empty_action_set'
    assert controller.snapshot_state()['history']==[]
