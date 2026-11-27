"""Full/half Kelly arithmetic for cost-net binary trade returns.

This module does NOT estimate/certify probabilities or grant native entry
permission. Its caller must supply verified OOS calibration, compatible exit
rules, and the existing account/PAE/native risk ceilings.
"""
from decimal import Decimal, ROUND_FLOOR
import math

VERSION = 'LES_V7_FULL_HALF_KELLY_R1'


def policy():
    return dict(version=VERSION, signal_multipliers=dict(BUY=1.,BUY_SMALL=.5),
        return_basis='NET_PNL_DIVIDED_BY_ENTRY_CASH_COST',
        probability='OOS_CALIBRATED_PROFIT_PROBABILITY_CONDITIONAL_ON_EXECUTED_ENTRY',
        sizing_order='KELLY_SIGNAL_MULTIPLIER_THEN_ACCOUNT_PAE_NATIVE_CAPS',
        missing_inputs='NO_KELLY_ORDER_NO_SCORE_OR_FILL_PROBABILITY_SUBSTITUTE',
        minimum_position_floor=False, leverage=False,
        calibration_certified_by_this_module=False)


def size(*, decision, probability=None, net_win_return=None, net_loss_return=None,
         equity=None, entry_cash_cost_per_share=None, available_budget=None,
         position_cap=None, pae_cap=None, native_share_ceiling=None):
    """The 50% factor applies once, BEFORE hard caps and integer rounding.

    w*=p/l-(1-p)/u is the capital fraction when a held position wins net u
    or loses net l.  p-(1-p)/(u/l) = l*w* is its risk fraction, not the
    invested-capital weight unless l=1.  Neither is a calibrated estimate.
    """
    unknown=dict(policy_version=VERSION,state='UNKNOWN',shares=0)
    if decision not in ('BUY','BUY_SMALL'):
        return dict(unknown,reason='KELLY_SIGNAL_NOT_EXECUTABLE')
    inputs=(probability,net_win_return,net_loss_return,equity,entry_cash_cost_per_share,
            available_budget,position_cap,pae_cap)
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) for v in inputs):
        return dict(unknown,reason='KELLY_CALIBRATED_TRADE_INPUTS_REQUIRED')
    if (not 0<probability<1 or net_win_return<=0 or not 0<net_loss_return<=1
            or equity<=0 or entry_cash_cost_per_share<=0 or available_budget<0
            or not 0<=position_cap<=1 or not 0<=pae_cap<=1
            or type(native_share_ceiling) is not int or native_share_ceiling<0):
        return dict(unknown,reason='KELLY_INPUTS_INVALID')
    d=lambda v:Decimal(str(v))
    p,u,l=map(d,(probability,net_win_return,net_loss_return))
    full=p/l-(1-p)/u
    if not math.isfinite(float(full)):
        return dict(unknown,reason='KELLY_INPUTS_OUT_OF_NUMERIC_SUPPORT')
    multiplier=d(policy()['signal_multipliers'][decision])
    selected=max(Decimal(0),full)*multiplier
    weight=min(selected,d(position_cap),d(pae_cap),Decimal(1))
    budget=min(d(equity)*weight,d(available_budget))
    qty=min(native_share_ceiling,int((budget/d(entry_cash_cost_per_share)).to_integral_value(rounding=ROUND_FLOOR)))
    return dict(policy_version=VERSION,state='PASS' if qty>0 else 'NO_ORDER',
        reason='KELLY_SIZED' if qty>0 else 'KELLY_NO_POSITIVE_EDGE_OR_CAPACITY',shares=qty,
        full_kelly_capital_fraction=float(full),full_kelly_risk_fraction=float(l*full),
        signal_multiplier=float(multiplier),uncapped_signal_fraction=float(selected),
        capped_capital_fraction=float(weight),budget=float(budget))
