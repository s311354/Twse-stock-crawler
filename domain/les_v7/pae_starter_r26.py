"""Versioned native PAE fourth-slot tactical admission; no rotation exception."""
from dataclasses import dataclass
from math import isfinite
from typing import ClassVar

from domain.les_v7.contracts import identity
from domain.les_v7.entry_policy_r9 import R9PortfolioSecurityV2, pae_admission
from domain.les_v7.policy_r26 import BASELINE_VERSION, starter_policy
from domain.les_v7.rule_score_r28 import BASELINE_VERSION as R28
from domain.les_v7.policy_r29 import BASELINE_VERSION as R29
from domain.les_v7.policy_r30 import BASELINE_VERSION as R30
from domain.les_v7.policy_r31 import BASELINE_VERSION as R31
from domain.strategies.portfolio_allocation_v2_utils import normalized_confidence


@dataclass(frozen=True)
class R26PortfolioSecurityV2(R9PortfolioSecurityV2):
    _policy: ClassVar[str] = BASELINE_VERSION
    native_baseline_policy_id: str = ""
    native_market: str = "TWSE"

    def __post_init__(self):
        super().__post_init__()
        from domain.les_v7.rule_baseline import baseline_policy
        if self.native_baseline_policy_id != identity(baseline_policy(self.native_market,version=self._policy)):
            raise ValueError("PAE_R26_NATIVE_POLICY_BINDING_MISMATCH")


@dataclass(frozen=True)
class R28PortfolioSecurityV2(R26PortfolioSecurityV2):
    """Same allocation economics, but verify the actual R28 market/policy hash."""
    _policy: ClassVar[str] = R28


@dataclass(frozen=True)
class R29PortfolioSecurityV2(R26PortfolioSecurityV2):
    _policy: ClassVar[str] = R29


@dataclass(frozen=True)
class R30PortfolioSecurityV2(R26PortfolioSecurityV2):
    _policy: ClassVar[str] = R30


@dataclass(frozen=True)
class R31PortfolioSecurityV2(R26PortfolioSecurityV2):
    _policy: ClassVar[str] = R31


def tactical_starter_ready(security):
    if not isinstance(security, R26PortfolioSecurityV2):return False
    admission = pae_admission(security)
    if (admission.get("quality", {}).get("evidence_ready") is not True
            or not admission.get("quality", {}).get("small_cap")
            or security.les_decision != "BUY_SMALL" or admission.get("tactical_small_allowed") is not True
            or admission.get("valuation", {}).get("state") not in {"ALLOWED", "ALLOWED_WITH_WARNING"}
            or security.fundamental_hard_exit or security.strategy_stop_breached
            or security.valuation_status != "COMPLETE" or security.risk_gate != "PASS"
            or security.falling_knife_state != "CLEAR" or security.liquidity_status != "PASS"
            or security.executable_shares <= 0 or not security.les_position_cap
            or security.current_weight != 0):return False
    numbers = (security.quality_score,security.quality_confidence,security.data_confidence,
        security.valuation_confidence,security.bear_cagr,security.base_cagr,security.bull_cagr,
        security.current_price,security.stop_price)
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not isfinite(v) for v in numbers):return False
    if not 0 < security.stop_price < security.current_price:return False
    if any(normalized_confidence(v) < starter_policy()["minimum_confidence"] for v in
            (security.quality_confidence,security.data_confidence,security.valuation_confidence)):return False
    return True
