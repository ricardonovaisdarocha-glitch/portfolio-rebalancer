"""Market data ingestion, return statistics and covariance estimation.

Financial logic summary
-----------------------
* Daily **log returns**  r_t = ln(P_t / P_{t-1})  from dividend/split-adjusted closes.
* **Expected returns** (mu): annualised historical mean of log returns (x252), shrunk
  toward the cross-sectional average with intensity ``MU_SHRINKAGE``. Raw sample means
  are extremely noisy; shrinking them stops the optimiser chasing past winners.
* **Covariance**: Ledoit-Wolf shrinkage on daily returns, annualised (x252). Shrinkage
  keeps the matrix well conditioned for 20+ assets and ~500 observations.
* The benchmark is included in the *same* Ledoit-Wolf fit so that ex-ante tracking
  error can be computed from one consistent covariance matrix. If the benchmark is itself a
  holding its own column is used (no duplicate), otherwise it is added under a reserved
  label. Every MarketData field is checked to be aligned to ``tickers``.
"""
from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

TRADING_DAYS = 252
_BENCH = "__benchmark__"  # reserved label for the benchmark inside the joint fit
MU_SHRINKAGE = 0.5  # 0 = pure historical mean, 1 = every asset gets the grand mean
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"
DEFAULT_PORTFOLIO_PATH = Path(__file__).resolve().parent.parent / "data" / "default_portfolio.json"


@dataclass
class Portfolio:
    """Holdings table indexed by ticker: name, asset_class, sector, shares (+ ref_price)."""

    positions: pd.DataFrame
    benchmark: str

    @property
    def tickers(self) -> list[str]:
        return list(self.positions.index)


@dataclass
class MarketData:
    """Everything the optimiser needs, aligned to ``tickers`` order."""

    tickers: list[str]
    prices: pd.Series          # latest price per ticker
    returns: pd.DataFrame      # daily log returns (dates x tickers)
    bench_returns: pd.Series   # benchmark daily log returns on identical dates
    mu: pd.Series              # annualised expected returns (shrunk)
    cov: pd.DataFrame          # annualised Ledoit-Wolf covariance (n x n)
    cov_bench: pd.Series       # annualised Cov(asset_i, benchmark)
    var_bench: float           # annualised benchmark variance
    benchmark: str
    source: str = "live"       # "live" | "cache" | "synthetic"

    def __post_init__(self) -> None:
        """Fail loudly if any array is not aligned to ``tickers`` (silent misalignment
        would corrupt every risk number, notably the tracking-error cross term)."""
        t = list(self.tickers)
        for name, idx in (
            ("prices", self.prices.index),
            ("mu", self.mu.index),
            ("cov rows", self.cov.index),
            ("cov columns", self.cov.columns),
            ("cov_bench", self.cov_bench.index),
            ("returns columns", self.returns.columns),
        ):
            if list(idx) != t:
                raise ValueError(f"MarketData.{name} is not aligned to tickers")
        if not self.returns.index.equals(self.bench_returns.index):
            raise ValueError("Benchmark returns are not on the same dates as asset returns")


def load_portfolio(path: Path | str = DEFAULT_PORTFOLIO_PATH) -> Portfolio:
    raw = json.loads(Path(path).read_text())
    df = pd.DataFrame(raw["positions"]).set_index("ticker")
    return Portfolio(positions=df, benchmark=raw.get("benchmark", "VT"))


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily log returns; first row (NaN) dropped."""
    return np.log(prices / prices.shift(1)).dropna(how="any")


def shrunk_expected_returns(returns: pd.DataFrame, shrinkage: float = MU_SHRINKAGE) -> pd.Series:
    """Annualised mean log return shrunk toward the cross-sectional mean."""
    hist = returns.mean() * TRADING_DAYS
    return (1.0 - shrinkage) * hist + shrinkage * hist.mean()


def build_market_data(
    prices: pd.DataFrame, benchmark: str, tickers: list[str], source: str = "live"
) -> MarketData:
    """Pure function: price history (assets + benchmark columns) -> MarketData.

    Handles a benchmark that is also a holding (see below).
    """
    if len(set(tickers)) != len(tickers):
        raise ValueError("Duplicate tickers in portfolio")
    needed = list(dict.fromkeys(tickers + [benchmark]))
    missing = [c for c in needed if c not in prices.columns]
    if missing:
        raise ValueError(f"No price data for: {missing}")
    px = prices[needed].dropna(how="any")  # identical trading dates for assets and benchmark
    if len(px) < 60:
        raise ValueError(f"Only {len(px)} aligned observations; need at least 60.")
    if benchmark in tickers:
        # Benchmark is a holding: use that column itself. Adding a duplicate column would let
        # Ledoit-Wolf shrink Cov(VTI, VTI-copy) below Var(VTI) and give a holder of 100%
        # benchmark a non-zero tracking error.
        bench_col, joint = benchmark, px[tickers].copy()
    else:
        bench_col, joint = _BENCH, px[tickers].copy()
        joint[_BENCH] = px[benchmark]
    rets = log_returns(joint)
    asset_rets = rets[tickers]
    bench = rets[bench_col].rename(benchmark)

    lw = LedoitWolf().fit(rets.values)  # columns: tickers (+ benchmark when it is not a holding)
    full = pd.DataFrame(lw.covariance_ * TRADING_DAYS, index=rets.columns, columns=rets.columns)
    return MarketData(
        tickers=tickers,
        prices=px[tickers].iloc[-1],
        returns=asset_rets,
        bench_returns=bench,
        mu=shrunk_expected_returns(asset_rets),
        cov=full.loc[tickers, tickers],
        cov_bench=full.loc[tickers, bench_col].rename(benchmark),
        var_bench=float(full.loc[bench_col, bench_col]),
        benchmark=benchmark,
        source=source,
    )


def fetch_prices(symbols: list[str], period: str = "2y", use_cache: bool = True) -> tuple[pd.DataFrame, str]:
    """Download adjusted closes via yfinance with a same-day on-disk cache."""
    key = hashlib.md5(("|".join(sorted(symbols)) + period).encode()).hexdigest()[:12]
    cache_file = CACHE_DIR / f"prices_{key}_{date.today().isoformat()}.pkl"
    if use_cache and cache_file.exists():
        return pickle.loads(cache_file.read_bytes()), "cache"

    import yfinance as yf  # imported lazily so tests/offline use never need the network

    raw = yf.download(symbols, period=period, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise ConnectionError("yfinance returned no data (network blocked or symbols invalid).")
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    if isinstance(close, pd.Series):
        close = close.to_frame(symbols[0])
    close = close.dropna(axis=1, how="all")
    absent = [s for s in symbols if s not in close.columns]
    if absent:
        raise ConnectionError(f"yfinance returned no data for: {absent}")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_bytes(pickle.dumps(close))
    return close, "live"


def load_market_data(portfolio: Portfolio, period: str = "2y", use_cache: bool = True) -> MarketData:
    symbols = portfolio.tickers + [portfolio.benchmark]
    prices, source = fetch_prices(symbols, period=period, use_cache=use_cache)
    return build_market_data(prices, portfolio.benchmark, portfolio.tickers, source=source)


def synthetic_market_data(portfolio: Portfolio, seed: int = 7, n_days: int = 504) -> MarketData:
    """Reproducible FAKE data for offline demo/tests. Not real market data: label it in any UI."""
    prices = synthetic_prices(portfolio, seed=seed, n_days=n_days)
    return build_market_data(prices, portfolio.benchmark, portfolio.tickers, source="synthetic")


def synthetic_prices(portfolio: Portfolio, seed: int = 7, n_days: int = 504) -> pd.DataFrame:
    """Simulated price history (one-factor + asset-class factor model), assets + benchmark."""
    rng = np.random.default_rng(seed)
    pos = portfolio.positions
    tickers = portfolio.tickers
    vol_by_class = {"Equity": 0.28, "Fixed Income": 0.07, "Alternatives": 0.17}
    mkt = rng.normal(0.0004, 0.010, n_days)
    cls_names = sorted(pos["asset_class"].unique())
    cls_f = {c: rng.normal(0.0, 0.005, n_days) for c in cls_names}
    cols: dict[str, np.ndarray] = {}
    for t in tickers:
        c = pos.loc[t, "asset_class"]
        ann_vol = vol_by_class.get(c, 0.2) * rng.uniform(0.8, 1.25)
        beta = {"Equity": 1.0, "Fixed Income": 0.1, "Alternatives": 0.3}.get(c, 0.5) * rng.uniform(0.7, 1.3)
        drift = rng.uniform(0.0, 0.0006) if c == "Equity" else rng.uniform(0.0, 0.0002)
        idio_sd = max(ann_vol / np.sqrt(TRADING_DAYS) - 0.006 * beta, 0.002)
        cols[t] = drift + beta * mkt + cls_f[pos.loc[t, "asset_class"]] + rng.normal(0, idio_sd, n_days)
    cols[portfolio.benchmark] = 0.0003 + 0.9 * mkt + rng.normal(0, 0.002, n_days)
    idx = pd.bdate_range(end=pd.Timestamp(date.today()), periods=n_days + 1)[1:]
    rets = pd.DataFrame(cols, index=idx)
    prices = np.exp(rets.cumsum())
    # Scale so the last price equals the reference price (keeps share counts meaningful).
    # Portfolios without a ref_price column (e.g. the default JSON) get a neutral 100.
    last_ref = {
        t: float(pos.loc[t, "ref_price"]) if "ref_price" in pos.columns else 100.0
        for t in tickers
    }
    last_ref[portfolio.benchmark] = 100.0
    return prices / prices.iloc[-1] * pd.Series(last_ref)
