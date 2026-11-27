"""Classify evidence without making missing inputs true."""
from collections.abc import Mapping

from domain.les_v7.contracts import identity, timestamp
from domain.strategies.low_entry_v6_hybrid import _Facts, _all


def veto_states(features):
    """Same five predicates as v6; a false conjunct proves no veto."""
    f = _Facts(features)
    c = f.compare
    reclaim = f.b("undercut_reclaim")
    regime = features.get("market_regime")
    return {
        "PERSISTENT_NEW_LOW": _all(c(("new_lows3",), lambda x: x >= 2),
            None if reclaim is None else not reclaim, c(("clv",), lambda x: x < 0)),
        "ACCELERATING_DECLINE": _all(c(("ema5_slope",), lambda x: x < 0),
            c(("ema20_slope",), lambda x: x < 0), c(("atr_expansion",), lambda x: x > 1.2),
            c(("r5", "atr_percent"), lambda x, a: x < -1.5 * a)),
        "HIGH_VOLUME_WEAK_SUPPORT_BREAK": _all(c(("close", "open"), lambda x, o: x < o),
            c(("clv",), lambda x: x < -.5), c(("volume_ratio",), lambda x: x > 1.5), f.b("support_break")),
        "UNRECOVERED_GAP": _all(c(("open", "support"), lambda o, s: o < s),
            c(("gap",), lambda x: x < 0), c(("close", "support"), lambda x, s: x < s)),
        "MARKET_RELATIVE_BREAKDOWN": _all(
            regime == "RISK_OFF" if regime in ("RISK_ON", "NEUTRAL", "RISK_OFF") else None,
            c(("rs20",), lambda x: x < 0), c(("rs_slope5",), lambda x: x < 0),
            c(("resilience",), lambda x: x < 0), f.b("new_low")),
    }


def bound_premise_failure(receipt, *, gate, cutoff):
    """Rejection-only: bind the existing native proof before its P/E annotation.

    The existing native validator still regenerates the producer receipt from
    the original sources. Never use this check to authorize a trade.
    """
    from domain.les_v7.entry_policy_r15 import _verified_early_eps_failure
    from domain.les_v7.valuation_eps_receipt import TACTICAL_PRODUCER
    from domain.les_v7.valuation_recovery_r15 import policy

    if not isinstance(receipt, Mapping) or gate is None:
        return None
    fixed = policy()
    try:
        if (gate.state != "FAIL" or gate.gate_id != "VALUATION"
                or gate.gate_version != TACTICAL_PRODUCER or receipt["gate_version"] != TACTICAL_PRODUCER
                or receipt["gate_id"] != gate.gate_id or receipt["state"] != gate.state
                or receipt["input_hash"] != gate.input_hash
                or tuple(receipt["input_ids"]) != gate.input_ids or len(gate.input_ids) != 1
                or tuple(receipt["proof_record_ids"]) != gate.proof_record_ids or len(gate.proof_record_ids) != 1
                or tuple(receipt["reason_codes"]) != gate.reasons
                or timestamp(receipt["checked_at"]) != timestamp(gate.checked_at)
                or timestamp(receipt["checked_at"]) != timestamp(cutoff)
                or timestamp(receipt["source_available_at"]) != timestamp(gate.source_available_at)
                or not timestamp(fixed["available_at"]) <= timestamp(gate.source_available_at) <= timestamp(cutoff)):
            return None
        # This is an independent diagnostic annotation, appended after _receipt().
        # No other key may be discarded from the producer's original proof body.
        diagnostic = dict(receipt["valuation_diagnostics"])
        diagnostic.pop("quote_pe_component", None)
        proof = dict(producer=TACTICAL_PRODUCER, gate_id="VALUATION", source_id=gate.input_ids[0],
            input_hash=gate.input_hash, result=diagnostic)
        if identity(proof) != gate.proof_record_ids[0]:
            return None
        stripped = dict(receipt, valuation_diagnostics=diagnostic)
        if _verified_early_eps_failure(stripped, cutoff=cutoff) is not None:
            return "VALUATION_VERIFIED_EPS_PREREQUISITE_FAIL"
        operating = {"NON_POSITIVE_REPORTED_" + period + "_" + field
                     for period in ("CURRENT", "PRIOR") for field in ("OPERATING_INCOME", "REVENUE")}
        if (len(gate.reasons) == 1 and gate.reasons[0] in operating
                and diagnostic.get("reasons") == list(gate.reasons)
                and diagnostic.get("status") == "FAIL"
                and diagnostic.get("return_basis") == "PRICE_RETURN_ONLY"
                and not {"inputs", "scenarios", "gate_checks", "observed_inputs"} & diagnostic.keys()
                and identity(diagnostic.get("policy")) == diagnostic.get("policy_id") == identity(fixed)):
            return "VALUATION_VERIFIED_OPERATING_PREREQUISITE_FAIL"
    except (KeyError, AttributeError, TypeError, ValueError, OverflowError):
        return None
    return None
