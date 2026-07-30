"""Copula Monte Carlo VaR — constant-vol (unadjusted) vs Hull–White vol-adjusted."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252
ROLLING_VOL_WINDOW = 30

MarginKind = Literal["normal", "t"]
CopulaKind = Literal["gaussian", "t"]


@dataclass(frozen=True)
class MarginSpec:
    kind: MarginKind
    df: float | None = None  # required when kind == "t"


@dataclass
class FittedMargin:
    kind: MarginKind
    loc: float
    scale: float
    df: float | None = None

    def cdf(self, x: np.ndarray) -> np.ndarray:
        if self.kind == "normal":
            return stats.norm.cdf(x, loc=self.loc, scale=self.scale)
        assert self.df is not None
        return stats.t.cdf(x, self.df, loc=self.loc, scale=self.scale)

    def ppf(self, u: np.ndarray) -> np.ndarray:
        u = np.clip(u, 1e-10, 1.0 - 1e-10)
        if self.kind == "normal":
            return stats.norm.ppf(u, loc=self.loc, scale=self.scale)
        assert self.df is not None
        return stats.t.ppf(u, self.df, loc=self.loc, scale=self.scale)


@dataclass
class MCVaRResult:
    label: str
    pnl: np.ndarray
    var_dollar: float
    var_pct: float
    portfolio_value: float
    percentile: float
    n_sims: int
    horizon: int
    extras: dict[str, float]
    asset_pnl: dict[str, np.ndarray]
    asset_var_dollar: dict[str, float]
    asset_marginal_var: dict[str, float]


def portfolio_shares(
    panel: pd.DataFrame,
    tickers: list[str],
    investments: dict[str, float],
    asof: pd.Timestamp,
) -> dict[str, float]:
    """Shares sized so dollar investment matches prices on `asof` (or nearest prior)."""
    sub = panel.loc[panel["date"] <= asof]
    if sub.empty:
        raise ValueError("No prices on or before the sizing date.")
    row = sub.iloc[-1]
    shares: dict[str, float] = {}
    for t in tickers:
        px = float(row[t])
        if px <= 0:
            raise ValueError(f"Non-positive price for {t}.")
        shares[t] = float(investments.get(t, 0.0)) / px
    return shares


def portfolio_value_series(
    panel: pd.DataFrame,
    tickers: list[str],
    shares: dict[str, float],
) -> pd.Series:
    value = sum(shares[t] * panel[t] for t in tickers)
    return pd.Series(value.to_numpy(), index=panel["date"], name="portfolio_value")


def asset_log_returns(panel: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    rets = np.log(panel[tickers] / panel[tickers].shift(1))
    return pd.concat([panel[["date"]], rets], axis=1).dropna().reset_index(drop=True)


def portfolio_log_returns(value: pd.Series) -> pd.Series:
    v = value.astype(float)
    if (v <= 0).any():
        raise ValueError(
            "Portfolio net value must stay positive for log-return VaR. "
            "Reduce short exposure or use a net-long book."
        )
    r = np.log(v / v.shift(1)).dropna()
    r.name = "log_return"
    return r


def rolling_vol(returns: pd.Series | np.ndarray, window: int = ROLLING_VOL_WINDOW) -> np.ndarray:
    """Rolling sample std of daily returns (min_periods = window)."""
    s = pd.Series(np.asarray(returns, dtype=float))
    return s.rolling(window=window, min_periods=window).std(ddof=1).to_numpy()


def vol_adjusted_returns(
    returns: np.ndarray,
    sigma: np.ndarray,
) -> np.ndarray:
    """
    Hull–White filter: r*_t = r_t × (σ_T / σ_t).
    Uses the last finite σ as today's vol; earlier NaNs are dropped by the caller.
    """
    r = np.asarray(returns, dtype=float)
    sig = np.asarray(sigma, dtype=float)
    if len(r) != len(sig):
        raise ValueError("returns and sigma length mismatch.")
    valid = np.isfinite(sig) & (sig > 0) & np.isfinite(r)
    if valid.sum() < 30:
        raise ValueError("Not enough observations after rolling-vol warm-up.")
    sig_t = float(sig[np.where(valid)[0][-1]])
    out = np.full_like(r, np.nan)
    out[valid] = r[valid] * (sig_t / np.maximum(sig[valid], 1e-12))
    return out


def fit_margin(x: np.ndarray, spec: MarginSpec) -> FittedMargin:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 30:
        raise ValueError("Need at least 30 returns to fit a margin.")
    if spec.kind == "normal":
        loc = float(np.mean(x))
        scale = float(np.std(x, ddof=1))
        if scale <= 0:
            raise ValueError("Degenerate normal scale.")
        return FittedMargin(kind="normal", loc=loc, scale=scale)
    df = float(spec.df) if spec.df is not None else 8.0
    if df <= 2:
        raise ValueError("Student-t degrees of freedom must be > 2.")
    # Method of moments with fixed ν: scale so Var = ν/(ν−2) * s² matches sample var.
    loc = float(np.mean(x))
    sample_var = float(np.var(x, ddof=1))
    scale = float(np.sqrt(sample_var * (df - 2.0) / df))
    if scale <= 0:
        raise ValueError("Degenerate Student-t scale.")
    return FittedMargin(kind="t", loc=loc, scale=scale, df=df)


def _to_uniform(x: np.ndarray, margins: list[FittedMargin]) -> np.ndarray:
    """Probability integral transform → U(0,1) ranks clipped away from {0,1}."""
    n, k = x.shape
    u = np.empty((n, k), dtype=float)
    for j in range(k):
        u[:, j] = margins[j].cdf(x[:, j])
    return np.clip(u, 1e-6, 1.0 - 1e-6)


def _gaussian_scores(u: np.ndarray) -> np.ndarray:
    return stats.norm.ppf(u)


def _corr_from_scores(scores: np.ndarray) -> np.ndarray:
    corr = np.corrcoef(scores, rowvar=False)
    # Numerical hygiene: force SPD via eigenvalue floor.
    corr = 0.5 * (corr + corr.T)
    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 1e-8)
    corr = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.diag(corr))
    corr = corr / np.outer(d, d)
    np.fill_diagonal(corr, 1.0)
    return corr


def fit_copula_corr(
    returns: np.ndarray,
    margins: list[FittedMargin],
    *,
    copula: CopulaKind,
    copula_df: float | None,
) -> tuple[np.ndarray, float | None]:
    """Estimate Gaussian / t-copula correlation from fitted-margin PITs."""
    u = _to_uniform(returns, margins)
    if copula == "gaussian":
        scores = _gaussian_scores(u)
        return _corr_from_scores(scores), None
    df = float(copula_df) if copula_df is not None else 8.0
    if df <= 2:
        raise ValueError("t-copula degrees of freedom must be > 2.")
    # Approximate t-copula calibration via normal-score correlation (common practical shortcut).
    scores = _gaussian_scores(u)
    return _corr_from_scores(scores), df


def _simulate_copula_uniforms(
    n_draws: int,
    corr: np.ndarray,
    *,
    copula: CopulaKind,
    copula_df: float | None,
    rng: np.random.Generator,
) -> np.ndarray:
    k = corr.shape[0]
    chol = np.linalg.cholesky(corr)
    z = rng.standard_normal(size=(n_draws, k)) @ chol.T
    if copula == "gaussian":
        return stats.norm.cdf(z)
    assert copula_df is not None
    chi = rng.chisquare(copula_df, size=n_draws)
    t_lat = z / np.sqrt(chi[:, None] / copula_df)
    return stats.t.cdf(t_lat, copula_df)


def simulate_h_day_asset_log_returns(
    *,
    margins: list[FittedMargin],
    corr: np.ndarray,
    copula: CopulaKind,
    copula_df: float | None,
    horizon: int,
    n_sims: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Multi-step i.i.d. daily draws from margins + copula.
    Returns array shape (n_sims, n_assets) of h-day log returns.
    """
    k = len(margins)
    total = n_sims * horizon
    u = _simulate_copula_uniforms(
        total, corr, copula=copula, copula_df=copula_df, rng=rng
    )
    daily = np.empty((total, k), dtype=float)
    for j in range(k):
        daily[:, j] = margins[j].ppf(u[:, j])
    daily = daily.reshape(n_sims, horizon, k)
    return daily.sum(axis=1)


def portfolio_pnl_from_h_returns(
    h_log_returns: np.ndarray,
    *,
    tickers: list[str],
    prices0: dict[str, float],
    shares: dict[str, float],
) -> tuple[np.ndarray, float, dict[str, np.ndarray]]:
    """Revalue book after h-day log moves; return (portfolio PnL, V0, per-asset PnL)."""
    v0 = sum(shares[t] * prices0[t] for t in tickers)
    asset_pnl: dict[str, np.ndarray] = {}
    vh = np.zeros(h_log_returns.shape[0], dtype=float)
    for j, t in enumerate(tickers):
        v0_i = shares[t] * prices0[t]
        vh_i = v0_i * np.exp(h_log_returns[:, j])
        asset_pnl[t] = vh_i - v0_i
        vh += vh_i
    return vh - v0, float(v0), asset_pnl


def _var_from_pnl(pnl: np.ndarray, percentile: float, portfolio_value: float) -> tuple[float, float]:
    """
    VaR at left-tail probability `percentile` (e.g. 0.05 → 5% VaR).
    Reported as a positive loss number.
    """
    if not 0.0 < percentile < 0.5:
        raise ValueError("Percentile (α) should be in (0, 0.5), e.g. 0.05 for 5% VaR.")
    q = float(np.quantile(pnl, percentile))
    var_dollar = -q
    var_pct = var_dollar / abs(portfolio_value) * 100.0 if portfolio_value != 0 else float("nan")
    return var_dollar, var_pct


def marginal_vars_from_scenarios(
    h_log_returns: np.ndarray,
    *,
    tickers: list[str],
    prices0: dict[str, float],
    shares: dict[str, float],
    percentile: float,
    base_var: float,
    bump_frac: float = 0.01,
) -> dict[str, float]:
    """
    Finite-difference marginal VaR contribution for each name.

    MVaR_i ≈ x_i × (VaR(x + ε e_i) − VaR(x)) / ε
    with ε = bump_frac × |x_i| (same simulated returns, bumped shares only).

    Reported in dollars (Euler-style contribution approximation).
    """
    out: dict[str, float] = {}
    for t in tickers:
        notional = shares[t] * prices0[t]
        bump = bump_frac * abs(notional) if abs(notional) > 1e-8 else bump_frac * 10_000.0
        shares_b = dict(shares)
        shares_b[t] = shares[t] + bump / prices0[t]
        pnl_b, v_b, _ = portfolio_pnl_from_h_returns(
            h_log_returns, tickers=tickers, prices0=prices0, shares=shares_b
        )
        var_b, _ = _var_from_pnl(pnl_b, percentile, v_b)
        # Sensitivity per $ of notional, then × current notional → contribution ($)
        sens = (var_b - base_var) / bump
        out[t] = sens * notional
    return out


def prepare_return_matrix(
    returns_df: pd.DataFrame,
    tickers: list[str],
    *,
    vol_adjust: bool,
    vol_window: int = ROLLING_VOL_WINDOW,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Build (n × k) estimation matrix.
    If vol_adjust, apply Hull–White scaling with rolling `vol_window` vol.
    Returns matrix and end-of-sample daily σ per ticker (for diagnostics).
    """
    raw = returns_df[tickers].to_numpy(dtype=float)
    n, k = raw.shape
    sigma_now: dict[str, float] = {}
    if not vol_adjust:
        for j, t in enumerate(tickers):
            sigma_now[t] = float(np.std(raw[:, j], ddof=1))
        return raw, sigma_now

    adj = np.empty_like(raw)
    valid_mask = np.ones(n, dtype=bool)
    for j, t in enumerate(tickers):
        sig = rolling_vol(raw[:, j], window=vol_window)
        adj_j = vol_adjusted_returns(raw[:, j], sig)
        adj[:, j] = adj_j
        finite = np.isfinite(adj_j)
        valid_mask &= finite
        sigma_now[t] = float(sig[np.where(np.isfinite(sig) & (sig > 0))[0][-1]])
    if valid_mask.sum() < 30:
        raise ValueError("Not enough overlapping vol-adjusted observations.")
    return adj[valid_mask], sigma_now


def run_monte_carlo_var(
    returns_df: pd.DataFrame,
    *,
    tickers: list[str],
    prices0: dict[str, float],
    shares: dict[str, float],
    margin_specs: dict[str, MarginSpec],
    copula: CopulaKind,
    copula_df: float | None,
    horizon: int,
    percentile: float,
    n_sims: int,
    seed: int,
    vol_adjust: bool,
    vol_window: int = ROLLING_VOL_WINDOW,
) -> MCVaRResult:
    """Fit margins + copula on (optionally vol-adjusted) returns and simulate VaR."""
    if horizon < 1:
        raise ValueError("Horizon must be ≥ 1 trading day.")
    if n_sims < 100:
        raise ValueError("Use at least 100 simulations.")

    matrix, sigma_now = prepare_return_matrix(
        returns_df, tickers, vol_adjust=vol_adjust, vol_window=vol_window
    )
    margins = [fit_margin(matrix[:, j], margin_specs[t]) for j, t in enumerate(tickers)]
    corr, fitted_copula_df = fit_copula_corr(
        matrix, margins, copula=copula, copula_df=copula_df
    )
    rng = np.random.default_rng(seed)
    h_rets = simulate_h_day_asset_log_returns(
        margins=margins,
        corr=corr,
        copula=copula,
        copula_df=fitted_copula_df,
        horizon=horizon,
        n_sims=n_sims,
        rng=rng,
    )
    pnl, v0, asset_pnl = portfolio_pnl_from_h_returns(
        h_rets, tickers=tickers, prices0=prices0, shares=shares
    )
    var_dollar, var_pct = _var_from_pnl(pnl, percentile, v0)
    asset_var_dollar = {
        t: _var_from_pnl(asset_pnl[t], percentile, shares[t] * prices0[t])[0]
        for t in tickers
    }
    asset_marginal_var = marginal_vars_from_scenarios(
        h_rets,
        tickers=tickers,
        prices0=prices0,
        shares=shares,
        percentile=percentile,
        base_var=var_dollar,
    )
    label = "Vol-adjusted MC VaR" if vol_adjust else "Unadjusted MC VaR"
    k = corr.shape[0]
    if k > 1:
        corr_mean = float((corr.sum() - np.trace(corr)) / (k * (k - 1)))
    else:
        corr_mean = 0.0
    return MCVaRResult(
        label=label,
        pnl=pnl,
        var_dollar=var_dollar,
        var_pct=var_pct,
        portfolio_value=v0,
        percentile=percentile,
        n_sims=n_sims,
        horizon=horizon,
        extras={
            **{f"sigma_{t}": sigma_now[t] for t in tickers},
            "corr_mean_offdiag": corr_mean,
        },
        asset_pnl=asset_pnl,
        asset_var_dollar=asset_var_dollar,
        asset_marginal_var=asset_marginal_var,
    )


def comparison_var_table(
    unadj: MCVaRResult,
    adj: MCVaRResult,
    tickers: list[str],
) -> pd.DataFrame:
    """Portfolio / standalone / marginal VaR for both methods."""
    rows: list[dict[str, object]] = [
        {
            "Measure": "Portfolio VaR ($)",
            "Unadjusted": unadj.var_dollar,
            "Vol-adjusted": adj.var_dollar,
        }
    ]
    for t in tickers:
        rows.append(
            {
                "Measure": f"{t} standalone VaR ($)",
                "Unadjusted": unadj.asset_var_dollar[t],
                "Vol-adjusted": adj.asset_var_dollar[t],
            }
        )
    for t in tickers:
        rows.append(
            {
                "Measure": f"{t} marginal VaR ($)",
                "Unadjusted": unadj.asset_marginal_var[t],
                "Vol-adjusted": adj.asset_marginal_var[t],
            }
        )
    return pd.DataFrame(rows)


def results_table(unadj: MCVaRResult, adj: MCVaRResult) -> pd.DataFrame:
    rows = []
    for res in (unadj, adj):
        rows.append(
            {
                "Model": res.label,
                "Horizon (days)": res.horizon,
                "α (percentile)": res.percentile,
                "Simulations": res.n_sims,
                "Portfolio value ($)": res.portfolio_value,
                "VaR ($)": res.var_dollar,
                "VaR (% of |V|)": res.var_pct,
            }
        )
    return pd.DataFrame(rows)
