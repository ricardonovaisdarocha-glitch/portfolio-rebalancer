"""Claude integration. Language only: parse intent, then explain pre-computed results.

Hard rule: the LLM never computes a number. Every figure it may quote is pre-formatted
by Python in ``build_memo_facts``; ``memo_is_grounded`` rejects any memo that contains a
figure not present in those facts (or the user's own prompt) and a deterministic
template memo is returned instead. A figure counts as present if it equals a fact or is
that fact correctly rounded to fewer decimals (12.3% may be written 12%, never 13%).
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal
from typing import Any

from dotenv import load_dotenv

from .optimizer import describe_constraints
from .schemas import RebalanceConstraints, RebalanceResult

log = logging.getLogger(__name__)
ASSET_CLASSES = ["Equity", "Fixed Income", "Alternatives"]
# Verified 2026-12-02 against the Claude API model table: "claude-sonnet-5-5" is Claude Sonnet
# 5.5 (exact ID, no date suffix). Override with ANTHROPIC_MODEL. Notes for this model family:
# forced tool_choice ("any"/"tool") returns a 400, and thinking is always on, so both calls
# below use tool_choice auto with an explicit instruction, and a low effort + roomy max_tokens.
DEFAULT_MODEL = "claude-sonnet-5-5"
_EFFORT_PREFIXES = ("claude-sonnet-5", "claude-opus-5", "claude-fable-5", "claude-mythos-5", "claude-haiku-5",
                    "claude-opus-4-6", "claude-opus-4-7", "claude-opus-4-8", "claude-sonnet-4-6")


class ConstraintParseError(ValueError):
    """The request could not be turned into valid constraints."""


def _client() -> Any:
    load_dotenv()
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key.")
    import anthropic

    return anthropic.Anthropic(api_key=key)


def _model() -> str:
    return os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL)


def _effort_kwargs(model: str, effort: str) -> dict[str, Any]:
    """``output_config.effort`` only on models that support it (older ones reject it)."""
    return {"output_config": {"effort": effort}} if model.startswith(_EFFORT_PREFIXES) else {}


# ------------------------------------------------------------------------------ parsing
def _parse_tool(sectors: list[str], tickers: list[str]) -> dict[str, Any]:
    num = {"type": "number"}
    return {
        "name": "set_constraints",
        "description": "Record the portfolio constraints the user asked for. Include ONLY fields the user "
                       "expressed; omit everything else so defaults apply. Weights are fractions (15% = 0.15).",
        "input_schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "max_single_position_weight": {**num, "description": "Max weight per position, e.g. 0.05"},
                "sector_caps": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False, "required": ["sector", "max_weight"],
                    "properties": {"sector": {"type": "string", "enum": sectors}, "max_weight": num}}},
                "asset_class_bounds": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False, "required": ["asset_class", "min_weight", "max_weight"],
                    "properties": {"asset_class": {"type": "string", "enum": ASSET_CLASSES},
                                   "min_weight": num, "max_weight": num}}},
                "max_turnover": {**num, "description": "One-way turnover cap as a fraction"},
                "exclude_tickers": {"type": "array", "items": {"type": "string", "enum": tickers}},
                "risk_aversion": {**num, "description": "Variance penalty. 1 = default. Only set if the user asks to "
                                  "reduce risk/volatility (use 5) or to take more risk (use 0.5)."},
                "transaction_cost_bps": num,
            },
        },
    }


_PARSE_SYSTEM = (
    "You translate portfolio-rebalancing requests into constraints. Always respond by calling the "
    "set_constraints tool exactly once, with no other text. "
    "Convert percentages to fractions. 'At least X%' of an asset class means min_weight=X, max_weight=1. "
    "'At most X%' means min_weight=0, max_weight=X. Map synonyms to the allowed names only "
    "(e.g. bonds -> Fixed Income, tech -> Technology). Never invent tickers, sectors, or limits the user did not state. "
    "If part of the request cannot be expressed with the allowed names, leave it out."
)


def _to_constraints(args: dict[str, Any], sectors: list[str], tickers: list[str]) -> RebalanceConstraints:
    canon_s = {s.lower(): s for s in sectors}
    canon_t = {t.upper(): t for t in tickers}
    canon_a = {a.lower(): a for a in ASSET_CLASSES}
    out: dict[str, Any] = {}
    errors: list[str] = []
    for k in ("max_single_position_weight", "max_turnover", "risk_aversion", "transaction_cost_bps"):
        if args.get(k) is not None:
            out[k] = float(args[k])
    caps = {}
    for item in args.get("sector_caps") or []:
        s = canon_s.get(str(item.get("sector", "")).lower())
        if s is None:
            errors.append(f"unknown sector {item.get('sector')!r}")
        else:
            caps[s] = float(item["max_weight"])
    if caps:
        out["sector_caps"] = caps
    bounds = {}
    for item in args.get("asset_class_bounds") or []:
        a = canon_a.get(str(item.get("asset_class", "")).lower())
        if a is None:
            errors.append(f"unknown asset class {item.get('asset_class')!r}")
        else:
            bounds[a] = (float(item["min_weight"]), float(item["max_weight"]))
    if bounds:
        out["asset_class_bounds"] = bounds
    ex = []
    for t in args.get("exclude_tickers") or []:
        if str(t).upper() in canon_t:
            ex.append(canon_t[str(t).upper()])
        else:
            errors.append(f"unknown ticker {t!r}")
    if ex:
        out["exclude_tickers"] = ex
    if errors:
        raise ConstraintParseError("Could not map the request to this portfolio: " + "; ".join(errors))
    try:
        return RebalanceConstraints(**out)  # only explicitly set fields -> model_fields_set is meaningful
    except Exception as e:  # pydantic ValidationError
        raise ConstraintParseError(f"Parsed constraints were invalid: {e}") from e


def parse_constraints(user_prompt: str, available_sectors: list[str], available_tickers: list[str]) -> RebalanceConstraints:
    """Plain English -> validated RebalanceConstraints (names restricted to the given universe)."""
    tool = _parse_tool(available_sectors, available_tickers)
    model = _model()
    resp = _client().messages.create(
        model=model, max_tokens=4096, system=_PARSE_SYSTEM, tools=[tool],  # tool_choice stays "auto"
        messages=[{"role": "user", "content": user_prompt}], **_effort_kwargs(model, "low"),
    )
    if getattr(resp, "stop_reason", None) == "refusal":
        raise ConstraintParseError("The model declined to process this request.")
    block = next((b for b in resp.content if getattr(b, "type", "") == "tool_use"), None)
    if block is None:
        raise ConstraintParseError("The model did not return structured constraints.")
    return _to_constraints(dict(block.input), available_sectors, available_tickers)


# ------------------------------------------------------------------------------ memo
def _pct(x: float, d: int = 1) -> str:
    return f"{x * 100:.{d}f}%"


def _pts(x: float) -> str:
    return f"{x * 100:+.1f} percentage points"


def relaxation_suggestions(result: RebalanceResult) -> list[str]:
    """Deterministic, ordered relaxation options for an INFEASIBLE result (no LLM involved)."""
    c, d = result.constraints_applied, result.diagnostics
    if result.status != "INFEASIBLE" or c is None:
        return []
    out: list[str] = []
    need, min_cap = d.get("all_but_turnover"), d.get("min_single_position_cap")
    cap_done = False
    if min_cap is not None and c.max_single_position_weight < min_cap - 1e-12:
        out.append(f"raise the single position cap to at least {_pct(math.ceil(min_cap * 200) / 200)}")
        cap_done = True
    if need is not None and need > c.max_turnover:
        out.append(f"raise the one-way turnover cap to at least {_pct(math.ceil(need * 200) / 200)}")
    for k, v in d.items():
        if not k.startswith("without_") or v is None or (cap_done and k == "without_single_position_cap"):
            continue
        label = k.removeprefix("without_").replace("_", " ")
        if need is None:
            out.append(f"relax the {label}")
        elif v <= c.max_turnover:
            out.append(f"relax the {label} (turnover needed would then be {_pct(v, 2)})")
    return out


def build_memo_facts(result: RebalanceResult) -> dict[str, Any]:
    """Every figure the memo may cite, pre-formatted. Deltas are computed here, not by the LLM."""
    c = result.constraints_applied
    facts: dict[str, Any] = {
        "status": result.status,
        "portfolio_value": f"${result.portfolio_value_usd:,.0f}",
        "constraints": describe_constraints(c) if c else "",
    }
    pre = result.pre_metrics
    if result.status == "INFEASIBLE":
        facts["infeasibility_reason"] = result.infeasibility_reason
        need = result.diagnostics.get("all_but_turnover")
        if need is not None:
            facts["minimum_turnover_required"] = _pct(need, 2)
            facts["turnover_cap"] = _pct(c.max_turnover, 2)
        relax = relaxation_suggestions(result)
        facts["candidate_relaxations"] = relax
        facts["current_portfolio_volatility"] = _pct(pre.annualized_volatility)
        return facts

    post = result.post_metrics
    assert post is not None
    facts["pre_trade"] = {"volatility": _pct(pre.annualized_volatility), "sharpe": f"{pre.sharpe_ratio:.2f}",
                          "cvar_95_1day": _pct(pre.cvar_95, 2), "tracking_error": _pct(pre.tracking_error),
                          "top_5_concentration": _pct(pre.top_5_concentration)}
    facts["post_trade"] = {"volatility": _pct(post.annualized_volatility), "sharpe": f"{post.sharpe_ratio:.2f}",
                           "cvar_95_1day": _pct(post.cvar_95, 2), "tracking_error": _pct(post.tracking_error),
                           "top_5_concentration": _pct(post.top_5_concentration)}
    facts["changes"] = {
        "volatility": _pts(post.annualized_volatility - pre.annualized_volatility),
        "cvar_95_1day": _pts(post.cvar_95 - pre.cvar_95),
        "tracking_error": _pts(post.tracking_error - pre.tracking_error),
        "top_5_concentration": _pts(post.top_5_concentration - pre.top_5_concentration),
        "sharpe": f"{post.sharpe_ratio - pre.sharpe_ratio:+.2f}",
    }
    facts["risk_horizon_note"] = "VaR and CVaR are historical 1-day 95% figures, not annualised"
    facts["turnover"] = _pct(result.one_way_turnover, 2)
    facts["estimated_transaction_cost"] = f"${result.estimated_tc_usd:,.0f}"
    facts["number_of_trades"] = len(result.trades)
    facts["largest_trades"] = [f"{t.action} {t.shares} {t.ticker} (${t.notional_usd:,.0f})" for t in
                               sorted(result.trades, key=lambda t: -t.notional_usd)[:6]]
    if c:
        facts["constrained_sector_exposures"] = {
            s: f"{_pct(pre.sector_exposures.get(s, 0))} to {_pct(post.sector_exposures.get(s, 0))} (cap {_pct(cap)})"
            for s, cap in c.sector_caps.items()}
        facts["constrained_asset_classes"] = {
            a: f"{_pct(pre.asset_class_exposures.get(a, 0))} to {_pct(post.asset_class_exposures.get(a, 0))} "
               f"(bounds {_pct(lo)} to {_pct(hi)})" for a, (lo, hi) in c.asset_class_bounds.items()}
        facts["excluded_tickers"] = c.exclude_tickers
    viol = result.max_constraint_violation
    facts["constraint_compliance"] = (
        "all constraints satisfied" if viol <= 1e-4 else
        f"all constraints satisfied to within {viol * 1e4:.1f} basis points, due to whole-share rounding")
    return facts


_NUM = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
# Numbers that are part of fixed labels in the memo ("95% CVaR", "1-day"), never data.
_LABEL_NUMBERS = {Decimal(95), Decimal(1)}


def _numbers(text: str) -> list[Decimal]:
    """Unsigned decimal figures in ``text`` (sign, $, % and thousands separators ignored)."""
    return [Decimal(m.replace(",", "")) for m in _NUM.findall(text)]


def _decimals(d: Decimal) -> int:
    return max(0, -d.as_tuple().exponent)


def _is_rounding_of(token: Decimal, fact: Decimal) -> bool:
    """True if ``token`` equals ``fact`` or ``fact`` correctly rounded to fewer decimals."""
    if token == fact:
        return True
    places = _decimals(token)
    if places >= _decimals(fact):  # a figure may not claim more precision than its source
        return False
    q = Decimal(1).scaleb(-places)
    return any(fact.quantize(q, rounding=r) == token for r in (ROUND_HALF_UP, ROUND_HALF_EVEN))


def _fact_values(obj: Any) -> list[str]:
    """Leaf values of the facts (not keys, so label digits in key names allow nothing)."""
    if isinstance(obj, dict):
        return [x for v in obj.values() for x in _fact_values(v)]
    if isinstance(obj, (list, tuple)):
        return [x for v in obj for x in _fact_values(v)]
    return [str(obj)]


def memo_is_grounded(memo: str, facts: dict[str, Any], user_prompt: str) -> bool:
    """True if every figure in the memo is traceable to the facts or to the user's own prompt.

    Tolerant of display rounding (12.3% -> "12%", 1,234.56 -> "1,235") and of trailing zeros
    (15.0% == 15%); strict otherwise: 13%, 12.4%, or an invented 12.30% from a 12.3% source
    are all rejected.
    """
    facts_nums = [n for v in _fact_values(facts) for n in _numbers(v)]
    prompt_nums = set(_numbers(user_prompt))
    for tok in _numbers(memo):
        if tok in _LABEL_NUMBERS or tok in prompt_nums:
            continue
        if not any(_is_rounding_of(tok, f) for f in facts_nums):
            return False
    return True


def template_memo(result: RebalanceResult) -> str:
    """Deterministic fallback; same facts, no LLM."""
    f = build_memo_facts(result)
    if result.status == "INFEASIBLE":
        s = f"The requested constraints cannot all be met. {f['infeasibility_reason']}"
        if f["candidate_relaxations"]:
            s += " Smallest practical relaxation: " + "; or ".join(f["candidate_relaxations"]) + "."
        return s
    tr = "; ".join(f["largest_trades"][:4]) or "no trades"
    return (f"We propose {f['number_of_trades']} trades ({tr}) with one-way turnover of {f['turnover']} and estimated "
            f"transaction costs of {f['estimated_transaction_cost']}. Volatility moves from {f['pre_trade']['volatility']} to "
            f"{f['post_trade']['volatility']}, 95% 1-day CVaR from {f['pre_trade']['cvar_95_1day']} to {f['post_trade']['cvar_95_1day']}, "
            f"and tracking error from {f['pre_trade']['tracking_error']} to {f['post_trade']['tracking_error']}. "
            f"Result: {f['constraint_compliance']}. Return and risk figures are model estimates from historical data, "
            f"not guarantees.")


_MEMO_SYSTEM = (
    "You are a fiduciary wealth-management assistant writing a client rationale. You are given a JSON object of "
    "pre-computed facts. Rules: (1) Use ONLY numbers that appear verbatim in the JSON; never calculate, round, "
    "convert or invent any figure. (2) Write ONE concise paragraph, plain language, no headings or bullets. "
    "(3) If status is OPTIMAL: summarise the key trades, what changed in risk, and that constraints were met "
    "(mention rounding only if the JSON does). Always call CVaR the 1-day 95% CVaR. Note that figures are "
    "historical model estimates, not guarantees. "
    "(4) If status is INFEASIBLE: explain which constraints conflict and recommend the smallest relaxation, choosing "
    "only from candidate_relaxations. (5) Do not use em dashes."
)


def generate_client_memo(result: RebalanceResult, user_prompt: str) -> str:
    """Fiduciary rationale grounded strictly in ``result``. Falls back to a template on any issue."""
    facts = build_memo_facts(result)
    try:
        model = _model()
        resp = _client().messages.create(
            model=model, max_tokens=2000, system=_MEMO_SYSTEM, **_effort_kwargs(model, "low"),
            messages=[{"role": "user", "content": f"Client request: {user_prompt}\n\nFacts JSON:\n{json.dumps(facts, indent=2)}"}],
        )
        if getattr(resp, "stop_reason", None) == "refusal":
            return template_memo(result)
        memo = "".join(getattr(b, "text", "") for b in resp.content).strip()
    except Exception as e:  # no key, network, API error
        log.warning("Memo LLM unavailable (%s); using template.", e)
        return template_memo(result)
    if not memo or not memo_is_grounded(memo, facts, user_prompt):
        log.warning("Memo contained ungrounded figures; using template.")
        return template_memo(result)
    return memo
