"""Synthetic forward-only R26 tests; no historical return/performance claim."""
from copy import deepcopy
from dataclasses import asdict, replace
import datetime as dt
import json
from unittest.mock import patch

import pytest
from domain.les_v7.contracts import identity
from domain.les_v7.policy_r26 import BASELINE_VERSION, AVAILABLE_AT, STARTER_REASON, entry_policy
from domain.les_v7.rule_baseline import baseline_policy, require_baseline_policy, current_source_baseline_version
from domain.les_v7.report import validate_report
from domain.les_v7.plan_r19 import evaluate_entry, plan_from_record
from domain.les_v7.pae_starter_r26 import R26PortfolioSecurityV2, tactical_starter_ready
from domain.les_v7.entry_policy_r9 import R9PortfolioSecurityV2
from domain.strategies.portfolio_allocation_v2 import PortfolioAllocationEngineV2
from domain.strategies.portfolio_allocation_v2_contracts import PortfolioSecurityV2,PortfolioAllocationRequestV2
from tests.test_v7_r19_pipeline import native
from tests.test_v7_r25_pipeline import bound_market

AT='2026-10-30T08:00:00Z'


@pytest.fixture(scope='module')
def pair():
    values={}
    for kind in ('neutral','core','pullback','discovery'):
        with patch('tests.test_v7_r25_pipeline.AT',AT):value=bound_market(kind)
        values[kind]=(native(value,'V7_RULE_BASED_BASELINE_R25'),native(value,BASELINE_VERSION))
    return values


def test_preserves_r25_identity_and_temporal_policy_boundary():
    old=baseline_policy(version='V7_RULE_BASED_BASELINE_R25');new=baseline_policy(version=BASELINE_VERSION)
    assert identity(old)=='60505422cd352df274fa795c3ca1333bcd455064dbbace228bf8b6b93aeb0ac5'
    assert new['predecessor_policy_id']==identity(old)
    for key in ('source_policy','quality_policy','valuation_policy','entry_admission_policy','native_risk_limits','tactical_risk_limits','score_policy'):
        assert new[key]==old[key]
    assert new['reference_policy']['pullback_entry_r26']==entry_policy()
    assert new['native_open_slot_policy']['maximum_weight']==.025
    with pytest.raises(ValueError):require_baseline_policy(new,market='TWSE',cutoff='2026-10-29T20:00:00Z')
    assert current_source_baseline_version('2026-10-29T20:00:00Z')=='V7_RULE_BASED_BASELINE_R25'


@pytest.mark.parametrize('kind',['neutral','core','pullback','discovery'])
def test_native_reconstructs_new_bands_with_fixed_stop_target_and_same_account(pair,kind):
    old,new=pair[kind];before=deepcopy(new)
    validate_report(new)
    a,b=old['diagnostics'],new['diagnostics']
    for key in ('stop','target','atr','reference_shares'):
        assert b['reference_plan'][key]==a['reference_plan'][key]
    assert b['reference_plan']['band'][0]<=a['reference_plan']['band'][0]
    assert b['reference_plan']['band'][1]>=a['reference_plan']['band'][1]
    assert new['pae_authorization']['account_sha256']==old['pae_authorization']['account_sha256']
    plan=plan_from_record(b['reference_plan']);ref=b['rule_baseline']['policy']['reference_policy']
    checked=evaluate_entry(plan,plan.band[1],ref,starter=True)
    assert checked['state']=='PASS' and checked['minimum_net_rr']==1.
    assert checked['net_rr']>=1. and checked['stop_atr']<=2.5
    assert not evaluate_entry(plan,plan.target,ref,starter=True)['state']=='PASS'
    assert not evaluate_entry(plan,plan.stop,ref,starter=True)['state']=='PASS'
    assert new==before


def test_at_least_one_causal_structural_band_really_expands(pair):
    assert any(new['diagnostics']['reference_plan']['band']!=old['diagnostics']['reference_plan']['band'] for old,new in pair.values())


def test_cannot_rehash_a_new_band_or_weaken_policy_operands(pair):
    _,report=pair['neutral'];broken=deepcopy(report)
    broken['diagnostics']['reference_plan']['band'][0]-=.1
    with pytest.raises(ValueError):validate_report(broken)
    plan=plan_from_record(report['diagnostics']['reference_plan'])
    ref=deepcopy(report['diagnostics']['rule_baseline']['policy']['reference_policy'])
    ref['pullback_entry_r26']['tactical_minimum_net_rr']=.1
    with pytest.raises(ValueError):evaluate_entry(plan,plan.band[0],ref,starter=True)


def security(pair):
    _,report=pair['neutral'];a=report['diagnostics']['entry_admission'];p=report['diagnostics']['reference_plan']
    assert report['pae_authorization']['authorized']
    return R26PortfolioSecurityV2(stock_id='2330',quality_status=a['quality']['native_status'],quality_score=a['quality']['score'],
        quality_confidence=100.,data_confidence=100.,valuation_status='COMPLETE',valuation_gate=a['valuation']['native_state'],
        valuation_confidence=100.,bear_cagr=-.3,base_cagr=-.1,bull_cagr=.1,
        les_decision='BUY_SMALL',risk_gate='PASS',falling_knife_state='CLEAR',liquidity_status='PASS',
        executable_shares=report['pae_authorization']['indicative_shares'],les_position_cap=.005,risk_budget_weight=.005,liquidity_weight_cap=.005,
        current_price=p['entry'],stop_price=p['stop'],entry_admission_json=json.dumps(a),
        native_baseline_policy_id=identity(baseline_policy(version=BASELINE_VERSION)))


def request(candidate,count=3):
    holdings=tuple(PortfolioSecurityV2(stock_id=str(1100+i),current_weight=.05,current_price=100.,
        erem_decision='HOLD',erem_data_sufficient=True,erem_holding_confidence=80.,
        quality_status='PASS',quality_score=80.,quality_confidence=100.,data_confidence=100.,
        valuation_status='COMPLETE',valuation_gate='PASS',valuation_confidence=100.,bear_cagr=.05,base_cagr=.1,bull_cagr=.2) for i in range(count))
    return PortfolioAllocationRequestV2(portfolio_id='SYNTHETIC_R26',decision_time=dt.datetime.fromisoformat(AT),
        account_equity=1000000.,available_cash=1000000*(1-.05*count),holdings=holdings,candidates=(candidate,))


def test_only_explicit_native_r26_can_allocate_small_fourth_slot_below_cer_hurdle(pair):
    candidate=security(pair);engine=PortfolioAllocationEngineV2()
    assert tactical_starter_ready(candidate)
    decision=engine.allocate(request(candidate));line=next(x for x in decision.lines if x.stock_id=='2330')
    assert line.action.value=='STARTER' and 0<line.target_weight<=.025
    assert STARTER_REASON in line.reason_codes and line.portfolio_improvement is False
    assert line.evaluation.cer < line.evaluation.required_return
    old=R9PortfolioSecurityV2(**{k:v for k,v in asdict(candidate).items() if k not in ('native_baseline_policy_id','native_market')})
    assert not any(x.stock_id=='2330' and x.target_weight>0 for x in engine.allocate(request(old)).lines)
    assert not any(x.stock_id=='2330' and x.target_weight>0 for x in engine.allocate(request(candidate,4)).lines)


@pytest.mark.parametrize('damage',[{'fundamental_hard_exit':True},{'valuation_status':'UNKNOWN'},{'base_cagr':None},
    {'data_confidence':50.},{'risk_gate':'UNKNOWN'},{'executable_shares':0.},{'liquidity_status':'UNKNOWN'}])
def test_tactical_starter_keeps_necessary_gates_and_unknowns_blocked(pair,damage):
    candidate=replace(security(pair),**damage)
    assert not tactical_starter_ready(candidate)
    assert not any(x.stock_id=='2330' and x.target_weight>0 for x in PortfolioAllocationEngineV2().allocate(request(candidate)).lines)


def test_public_analysis_adapter_preserves_native_policy_identity_and_quota():
    from application.analysis_dataset import AnalysisDatasetBuilder
    from application.portfolio_allocation_v2 import PortfolioAllocationV2Pipeline
    from application.portfolio_contracts import PortfolioRuntimeContext
    with patch('tests.test_v7_r25_pipeline.AT',AT):value=bound_market('neutral')
    with patch('domain.les_v7.rule_baseline.current_source_baseline_version',return_value=BASELINE_VERSION):
        decision=AnalysisDatasetBuilder().build_decisions(value,[[1,1,1,1,.01]])[0]
    report=json.loads(decision.value('LES v7 Report'));account=report['pae_authorization']['account']
    pipeline=PortfolioAllocationV2Pipeline()
    pipeline._validate_v7_account(decision,account['value'],account['available_cash'],())
    context=PortfolioRuntimeContext(account_equity=account['value'],current_cash=account['available_cash'],positions=(),default_sector='ELEC')
    candidate=pipeline._security(decision,context,position=None)
    assert isinstance(candidate,R26PortfolioSecurityV2)
    assert candidate.native_baseline_policy_id==identity(baseline_policy(version=BASELINE_VERSION))
    assert candidate.executable_shares==report['pae_authorization']['indicative_shares']
    assert candidate.les_position_cap<=report['pae_authorization']['maximum_total_weight']


def test_forward_daily_activation_has_no_effect_on_retained_policy_dates():
    from domain.les_v7.policy_r26 import DAILY_ACTIVATED_AT
    assert DAILY_ACTIVATED_AT is not None
    assert current_source_baseline_version(DAILY_ACTIVATED_AT)==BASELINE_VERSION
    assert current_source_baseline_version('2026-10-29T20:00:00Z')=='V7_RULE_BASED_BASELINE_R25'
