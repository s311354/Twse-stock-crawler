"""Fixed TWSE ELEC tactical starter. The stop taper is a score, never a new stop."""
from math import fsum, isfinite

from domain.les_v7.contracts import FACTORS
from domain.les_v7.policy_r29 import apply_verified_starter
from domain.les_v7.policy_r30 import starter_policy as predecessor

BASELINE_VERSION = "V7_RULE_BASED_BASELINE_R31"
AVAILABLE_AT = "2026-11-21T10:21:00Z"
DAILY_ACTIVATED_AT = "2026-11-22T07:06:55.979683+00:00"  # stamped under the deployment lock


def starter_policy():
    return dict(predecessor(), version="V7_VERIFIED_TACTICAL_STARTER_R31", starter_minimum=30.,
        stop_taper=dict(slot="execution:stop", points=4., full_fraction=.08, zero_fraction=.16,
                        full_atr=1.5, zero_atr=2.5, aggregation="MAX_NOT_ADD"))


def _refine(calc, stop, execution, fixed):
    band = execution["tactical"]["band"]
    entry, atr = band["entry"], band["stop_atr"]
    if (execution["assessment_id"] != calc["r19_route_evaluation"]["execution_assessment_id"]
            or any(r["state"] != "PASS" for r in (execution, execution["liquidity"], execution["tactical"],
                                                  execution["tactical"]["close"], band))
            or not all(type(v) in (int,float) and isfinite(v) and v > 0 for v in (entry, stop, atr))
            or stop >= entry or entry != band["executable_band"][1]):
        raise ValueError("R31_UNVERIFIED_STOP_TAPER")
    def taper(value, full, zero):
        return min(1., max(0., (zero-value)/(zero-full)))
    ledger = calc["score_evidence"]
    slot, = (c for c in ledger["conditions"] if c["id"] == fixed["slot"])
    if not slot["observed"] or slot["weight"] != fixed["points"]:
        raise ValueError("R31_INVALID_STOP_SLOT")
    frac = min(taper((entry-stop)/entry, fixed["full_fraction"], fixed["zero_fraction"]),
               taper(atr, fixed["full_atr"], fixed["zero_atr"]))
    if frac <= slot["fraction"]:
        return
    slot["sources"].append(dict(kind=BASELINE_VERSION, previous_fraction=slot["fraction"],
        band_high=entry, stop=stop, stop_atr=atr, execution_assessment_id=execution["assessment_id"]))
    slot.update(rule=BASELINE_VERSION, fraction=frac, earned_points=frac*slot["weight"])
    components = ledger["components"]
    earned = fsum(c["earned_points"] for c in ledger["conditions"] if c["group"] == slot["group"])
    components[slot["group"]]["earned_points"] = calc["factor_ledger"][slot["group"]]["earned"] = earned
    raw = fsum(c["earned_points"] for c in ledger["conditions"])
    ledger.update(formal_score=raw, earned_points=raw)
    calc["factors"] = tuple(components[k]["earned_points"]/components[k]["total_weight"] for k in FACTORS)


def apply_starter(calc, plan, execution):
    fixed = starter_policy()
    return apply_verified_starter(calc, fixed, "r31_starter",
        refine_verified=lambda: _refine(calc, plan.stop, execution, fixed["stop_taper"]))
