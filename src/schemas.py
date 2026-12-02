"""Pydantic v2 models shared by the optimizer, the LLM layer and the UI."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RebalanceConstraints(BaseModel):
    """User constraints. Weights/turnover are fractions (0.15 = 15%)."""

    model_config = ConfigDict(extra="forbid")

    max_single_position_weight: float = Field(0.15, gt=0.0, le=1.0)
    sector_caps: dict[str, float] = Field(default_factory=dict)
    asset_class_bounds: dict[str, tuple[float, float]] = Field(default_factory=dict)
    max_turnover: float = Field(0.25, ge=0.0, le=1.0)
    exclude_tickers: list[str] = Field(default_factory=list)
    risk_aversion: float = Field(1.0, ge=0.0)
    # Charged on the notional of EVERY trade, buys and sells alike. A round trip therefore
    # costs 2x this; total cost = bps/10,000 x gross traded notional (= 2 x one-way turnover x value).
    transaction_cost_bps: float = Field(
        10.0, ge=0.0, description="bps of notional on each buy and each sell (two-sided)")

    @field_validator("sector_caps")
    @classmethod
    def _caps_in_range(cls, v: dict[str, float]) -> dict[str, float]:
        for k, cap in v.items():
            if not 0.0 <= cap <= 1.0:
                raise ValueError(f"sector cap for {k} must be within [0, 1]")
        return v

    @field_validator("asset_class_bounds")
    @classmethod
    def _bounds_valid(cls, v: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
        for k, (lo, hi) in v.items():
            if not (0.0 <= lo <= hi <= 1.0):
                raise ValueError(f"asset class bounds for {k} must satisfy 0 <= lb <= ub <= 1")
        return v

    @field_validator("exclude_tickers")
    @classmethod
    def _upper(cls, v: list[str]) -> list[str]:
        return [t.upper() for t in v]


class TradeOrder(BaseModel):
    ticker: str
    action: Literal["BUY", "SELL"]
    shares: int
    price: float
    notional_usd: float
    weight_before: float
    weight_after: float
    weight_delta: float


class PortfolioMetrics(BaseModel):
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    var_95: float = Field(description="Historical 1-day 95% VaR, positive loss fraction of portfolio value")
    cvar_95: float = Field(description="Historical 1-day 95% CVaR (mean loss beyond VaR), positive fraction")
    tracking_error: float = Field(description="Ex-ante annualised tracking error vs the benchmark")
    top_5_concentration: float
    sector_exposures: dict[str, float]
    asset_class_exposures: dict[str, float]
    # Explicit labels for the risk-horizon of var_95 / cvar_95 (never annualised).
    var_horizon_days: int = 1
    var_confidence: float = 0.95


class RebalanceResult(BaseModel):
    status: Literal["OPTIMAL", "INFEASIBLE"]
    pre_metrics: PortfolioMetrics
    post_metrics: Optional[PortfolioMetrics] = None
    trades: list[TradeOrder] = Field(default_factory=list)
    # One-way turnover = 0.5 x gross_traded_usd / portfolio value, from the executed trades.
    one_way_turnover: float = 0.0
    # Sum of |notional| over all executed buys AND sells.
    gross_traded_usd: float = 0.0
    # = transaction_cost_bps / 10,000 x gross_traded_usd (same convention as the objective).
    estimated_tc_usd: float = 0.0
    infeasibility_reason: Optional[str] = None
    # Echo of the constraints actually applied, so the memo can cite them.
    constraints_applied: Optional[RebalanceConstraints] = None
    portfolio_value_usd: float = 0.0
    # Continuous optimiser solution (before whole-share rounding).
    target_weights: dict[str, float] = Field(default_factory=dict)
    # Largest constraint breach of the realised (integer-share) portfolio, as a weight
    # fraction. Non-zero only through whole-share rounding.
    max_constraint_violation: float = 0.0
    cash_residual_usd: float = 0.0
    # Infeasible case: minimum one-way turnover achievable if the named constraint group
    # were relaxed (None = still infeasible without it). "all_but_turnover" is the
    # minimum turnover needed to satisfy every non-turnover constraint.
    diagnostics: dict[str, Optional[float]] = Field(default_factory=dict)
