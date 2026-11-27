"""Paired R31 technical score experiment on frozen signal-close evidence."""
from math import fsum, isclose, isfinite

from domain.les_v7.policy_r31 import BASELINE_VERSION

VERSION = "R31_PULLBACK_CONFIRMATION_STUDY_V1"
STRENGTHS = (0., .5, 1.)


def bounded(value):
    return min(1., max(0., value))


def compare_scores(report):
    """Rescore existing slots; return no trade authorization or portfolio weight."""
    diagnostics = report["diagnostics"]
    baseline = diagnostics["rule_baseline"]
    if baseline["policy"]["policy_version"] != BASELINE_VERSION:
        raise ValueError("R31_SCORE_STUDY_VERSION_MISMATCH")
    score = report["envelope"]["score"]
    raw, final = score["raw_score"], score["final_score"]
    ledger = baseline["score_evidence"]["conditions"]
    if raw is None or final is None:
        return None
    reconstructed = fsum(c["weight"] * c["fraction"] for c in ledger if c["observed"])
    if not isclose(raw, reconstructed, abs_tol=1e-8):
        raise ValueError("R31_RAW_SCORE_RECONSTRUCTION_MISMATCH")
    features = baseline["features"]
    numbers = ("drawdown60", "clv", "rs20", "rsi_change", "cmf20")
    ready = all(type(features.get(k)) in (int, float) and isfinite(features[k]) for k in numbers)
    changes = {}
    if (ready and features.get("history_ready") is True and features.get("market_ready") is True
            and baseline["selection"]["status"] in {"REVERSAL", "TREND_PULLBACK", "NO_CLEAR_CONTEXT"}
            and -1 < features["drawdown60"] <= -.06):
        # Use the native CLV, excess-return and money-flow scaling curves.
        close = bounded(features["clv"] / .8)
        strength = bounded(features["rs20"] / .05)
        flow = bounded(features["cmf20"] / .20)
        confirmed = min(close, strength, flow)
        for c in ledger:
            if not c["observed"]:
                continue
            old = c["fraction"]
            if c["id"] == "structure:low_structure":
                new = old * (.5 + .5 * close)
            elif c["id"] == "structure:close_confirmation":
                new = max(old, confirmed) if features["rsi_change"] > 0 else old
            elif c["id"] == "momentum:rsi_recovery":
                new = old * (.5 + .5 * min(close, flow))
            else:
                continue
            changes[c["id"]] = c["weight"] * (new - old)
    delta = fsum(changes.values())
    penalty = score["total_penalty"]
    def final_at(value):
        return min(score["effective_cap"] if score.get("effective_cap") is not None else 100.,
                   max(0., value - penalty))
    if not isclose(final_at(raw), final, abs_tol=1e-8):
        raise ValueError("R31_FINAL_SCORE_RECONSTRUCTION_MISMATCH")
    return dict(version=VERSION, raw=raw, final=final, delta=delta, slot_changes=changes,
                alternatives=[dict(strength=w, raw=raw+w*delta, final=final_at(raw+w*delta))
                              for w in STRENGTHS])
