"""R19 fixed score and one verified execution assessment, without size feedback."""
from collections.abc import Mapping

from domain.les_v7.contracts import FACTORS
from domain.les_v7.decision import vetoes
from domain.les_v7.entry_policy_r18 import assess
from domain.les_v7.policy_r18 import SUPPORT_RESISTANCE_LIMIT
from domain.les_v7.policy_r27 import BASELINE_VERSION as R27
from domain.les_v7.rule_score_r28 import BASELINE_VERSION as R28, applied_penalties
from domain.les_v7.policy_r29 import BASELINE_VERSION as R29, apply_starter
from domain.les_v7.policy_r30 import BASELINE_VERSION as R30, apply_starter as apply_r30
from domain.les_v7.policy_r31 import BASELINE_VERSION as R31, apply_starter as apply_r31
from domain.les_v7.risk_r19 import require_assessment
from domain.les_v7.routing_r15 import _score
from domain.les_v7.routing_r17 import _structure_unknowns, _structure_failures
from domain.strategies.low_entry_v6_signals import hard_vetoes, veto_evidence_complete


def score_routes(prepared, *, selection, features, scored, trigger, plan, quality,
                 gates, native_features, risks, starter_gate, confirmed_gate,
                 valuation_receipt, entry_binding, config, execution_assessment):
    if not isinstance(entry_binding, Mapping): raise ValueError("R19_SOURCE_BINDING_REQUIRED")
    execution = require_assessment(execution_assessment, plan,
        prepared["policy"]["reference_policy"], native_features)
    variant = prepared["selection"].get("setup_variant")
    version = prepared["policy"]["policy_version"]
    r28 = version in {R28, R29, R30, R31}
    scoped = version in {R27, R28, R29, R30, R31}
    admission = assess(quality, gates, valuation_receipt, symbol=entry_binding["symbol"],
        cutoff=entry_binding["cutoff"], current_price=native_features.get("close"),
        setup_variant=variant, scoped_evidence=scoped)
    common = {"RISK_OFF": config.risk_off_score_increment} if features.get("market_regime") == "RISK_OFF" else {}
    core_penalties, tactical_penalties = dict(common), dict(common)
    if admission["core_points"]: core_penalties["VALUATION_PRICE_WARNING"] = admission["core_points"]
    grade = admission["tactical_grade"]
    if grade["price_points"] + grade["bear_points"] != admission["tactical_points"]:
        raise ValueError("R19_WARNING_COMPONENT_SUM_MISMATCH")
    if grade["price_points"]: tactical_penalties["R19_VALUATION_PRICE_WARNING"] = grade["price_points"]
    if grade["bear_points"]: tactical_penalties["R19_BEAR_SCENARIO_WARNING"] = grade["bear_points"]
    ledger = scored["score_evidence"]
    if r28:
        nominal = dict(core=core_penalties, tactical=tactical_penalties)
        scale_inputs = dict(raw=ledger["formal_score"],
            small_minimum=prepared["policy"]["unified_technical_policy"]["small_minimum"])
        core_penalties = applied_penalties(nominal["core"], **scale_inputs)
        tactical_penalties = applied_penalties(nominal["tactical"], **scale_inputs)
    core, tactical = _score(ledger, core_penalties), _score(ledger, tactical_penalties)
    states = {g.gate_id: g.state for g in gates}
    extra_vetoes = list(hard_vetoes(features))
    veto_ready = veto_evidence_complete(features)
    if scoped:
        from domain.les_v7.evidence_r27 import veto_states
        observed = veto_states(features)
        extra_vetoes = [name for name, state in observed.items() if state is True]
        # Regime is also a penalty input, independent of the veto predicates.
        veto_ready = (features.get("market_regime") in {"RISK_ON", "NEUTRAL", "RISK_OFF"}
            and all(state is not None for state in observed.values()))
    technical_vetoes = sorted(set(vetoes(native_features)) | set(extra_vetoes))
    technical_ready = bool(features.get("history_ready") and features.get("market_ready")
        and veto_ready and tactical["final_score"] is not None)
    unknowns = [name for name in ("DATA_INTEGRITY", "TRADING_STATUS", "SAFETY", "VALUATION")
                if states.get(name) == "UNKNOWN"]
    if not admission["quality"]["evidence_ready"]: unknowns.append("QUALITY")
    if grade["state"] == "UNKNOWN": unknowns.append("VALUATION")
    if not technical_ready: unknowns.append("TECHNICAL_INPUTS")
    if scoped and plan is not None and execution["tactical"]["state"] == "UNKNOWN":
        unknowns.append("EXECUTION_EVIDENCE")
    if plan is None: unknowns.extend(_structure_unknowns(prepared))
    failures = _structure_failures(prepared) if plan is None else []
    effective_risks = [r for r in risks if r != "VALUATION_FAIL"]
    blocked = bool(effective_risks or technical_vetoes or failures or admission["state"] == "BLOCKED")
    allowed = not blocked and not unknowns and admission["state"] == "ALLOWED" and technical_ready and plan is not None
    limits = prepared["policy"]["unified_technical_policy"]
    # No second pattern/strength/trigger boolean test: structure is in the plan,
    # strength in the fixed ledger, execution in the bound assessment exactly once.
    buy = bool(allowed and not variant and admission["core_buy_allowed"]
        and execution["core"]["state"] == "PASS" and core["final_score"] >= limits["buy_minimum"])
    small = bool(allowed and admission["tactical_small_allowed"]
        and execution["tactical"]["state"] == "PASS" and tactical["final_score"] >= limits["small_minimum"])
    route = "CORE" if buy else "TACTICAL"
    contract, penalties = (core, core_penalties) if buy else (tactical, tactical_penalties)
    neutral = variant == SUPPORT_RESISTANCE_LIMIT
    if blocked: decision = "NO_BUY"
    elif unknowns: decision = "DATA_INSUFFICIENT"
    elif not plan or selection.context == "NO_CLEAR_CONTEXT" and not neutral: decision = "WATCH_ONLY"
    elif admission["state"] == "UNKNOWN": decision = "DATA_INSUFFICIENT"
    elif buy: decision = "BUY"
    elif small: decision = "BUY_SMALL"
    elif contract["final_score"] < 55: decision = "AVOID"
    elif contract["final_score"] < limits["small_minimum"]: decision = "WATCH"
    else: decision = "ARMED"
    setup_state = "SUPPORT_RESISTANCE" if neutral else "NO_MATCH" if selection.context == "NO_CLEAR_CONTEXT" else "SELECTED"
    plan_state = ("UNKNOWN" if unknowns and plan is None else "NOT_APPLICABLE_NO_SETUP" if setup_state == "NO_MATCH" else
        "WAIT_STRUCTURE" if plan is None else "INVALID" if execution["tactical"]["state"] == "FAIL" else
        "READY" if execution["tactical"]["state"] == "PASS" else "UNKNOWN")
    routes = dict(schema="les-v7-core-tactical-routing/v4", selected_route=route,
        source_state="FAIL" if blocked else "UNKNOWN" if unknowns else "VERIFIED",
        source_unknowns=sorted(set(unknowns)), source_failures=failures, setup_state=setup_state,
        plan_state=plan_state, setup_variant=variant, execution_assessment_id=execution["assessment_id"],
        core=dict(score=core, penalties=core_penalties, admission=admission["core_grade"],
            close_risk=execution["core"]["close"], band_risk=execution["core"]["band"], buy_eligible=buy),
        tactical=dict(score=tactical, penalties=tactical_penalties, admission=grade,
            close_risk=execution["tactical"]["close"], band_risk=execution["tactical"]["band"], small_eligible=small),
        technical_confirmation="EXISTING_FIXED_FACTOR_LEDGER_ONLY", position_limits_affect_score=False,
        source_failures_compensable=False)
    if scoped:
        routes["legacy_veto_states"] = observed
    if r28:
        routes["nominal_penalties"] = nominal
    values = tuple(ledger["components"][name]["earned_points"] / ledger["components"][name]["total_weight"]
                   for name in FACTORS) if contract["raw_score"] is not None else None
    weights = tuple(prepared["policy"]["model_spec"]["factor_budgets"][name] / 100 for name in FACTORS)
    result = dict(score=contract, factors=values, weights=weights, penalties=penalties, caps={},
        decision=decision, score_evidence=ledger, factor_ledger=scored["factor_budgets"], trigger=trigger,
        hard_vetoes=extra_vetoes, technical_vetoes=technical_vetoes, entry_admission=admission,
        r19_route_evaluation=routes, reasons=["R19_" + route + "_SCORE", "R19_" + setup_state,
            "R19_" + plan_state, grade["reason"], *failures])
    if version == R31:
        return apply_r31(result, plan, execution)
    if version == R30:
        return apply_r30(result)
    return apply_starter(result) if version == R29 else result
