"""Streamlit: copula Monte Carlo VaR — unadjusted vs Hull–White vol-adjusted."""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from massive_data_engine import (
    DEFAULT_TICKERS,
    default_window_end,
    default_window_start,
    fetch_close_panel,
    fetch_yfinance_closes,
    load_close_panel,
    load_warehouse_metadata,
    slice_panel,
)
from var_engine import (
    ROLLING_VOL_WINDOW,
    TRADING_DAYS,
    MarginSpec,
    asset_log_returns,
    comparison_var_table,
    portfolio_log_returns,
    portfolio_shares,
    portfolio_value_series,
    rolling_vol,
    run_monte_carlo_var,
)

COLORS = ["#1E90FF", "#F7931A", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]

DEFAULT_INVESTMENTS = {
    "AAPL": 1_000_000.0,
    "MSFT": 1_000_000.0,
    "NVDA": 1_000_000.0,
    "TSLA": 1_000_000.0,
    "META": 1_000_000.0,
}

st.set_page_config(
    page_title="Vol-Adjusted Monte Carlo VaR",
    page_icon="📉",
    layout="wide",
)


def _enable_plotly_mathjax() -> None:
    st.components.v1.html(
        """
        <script>
        (function () {
          var doc = window.parent.document;
          if (doc.getElementById("plotly-mathjax")) return;
          window.parent.MathJax = {
            tex: { inlineMath: [['$', '$'], ['\\\\(', '\\\\)']] },
            svg: { fontCache: 'global' }
          };
          var s = doc.createElement('script');
          s.id = 'plotly-mathjax';
          s.async = true;
          s.src = 'https://cdnjs.cloudflare.com/ajax/libs/mathjax/2.7.5/MathJax.js?config=TeX-AMS-MML_SVG';
          doc.head.appendChild(s);
        })();
        </script>
        """,
        height=0,
    )


_enable_plotly_mathjax()


def _layout(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        hovermode="x unified",
        margin=dict(t=52, b=72, l=56, r=16),
        title=dict(text=title, x=0.5, xanchor="center", font=dict(size=14)),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
    )
    return fig


def _init_state() -> None:
    defaults = {
        "mode": "demo",
        "api_key": "",
        "api_unlocked": False,
        "n_stocks": 3,
        "applied": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


@st.cache_data(show_spinner="Loading default warehouse…")
def _load_default_panel() -> pd.DataFrame:
    return load_close_panel()


@st.cache_data(show_spinner="Downloading AAPL, MSFT, NVDA, TSLA, META (yfinance)…")
def _download_demo_panel(start: str, end: str) -> pd.DataFrame:
    return fetch_yfinance_closes(list(DEFAULT_TICKERS), start, end)


@st.cache_data(show_spinner="Fetching prices from Massive…")
def _fetch_custom_panel(
    tickers: tuple[str, ...],
    start: str,
    end: str,
    api_key: str,
) -> pd.DataFrame:
    return fetch_close_panel(list(tickers), start, end, api_key=api_key)


def _price_figure(dates: pd.Series, series: dict[str, pd.Series], title: str) -> go.Figure:
    fig = go.Figure()
    for i, (name, s) in enumerate(series.items()):
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=s,
                mode="lines",
                name=name,
                line=dict(color=COLORS[i % len(COLORS)], width=1.6),
            )
        )
    fig.update_yaxes(title_text="Price")
    return _layout(fig, title)


def _normalized_price_figure(
    dates: pd.Series, panel: pd.DataFrame, cols: list[str], title: str
) -> go.Figure:
    fig = go.Figure()
    for i, c in enumerate(cols):
        base = float(panel[c].iloc[0])
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=panel[c] / base * 100.0,
                mode="lines",
                name=c,
                line=dict(color=COLORS[i % len(COLORS)], width=1.6),
            )
        )
    fig.update_yaxes(title_text="Indexed price (start = 100)")
    return _layout(fig, title)


def _return_figure(dates: pd.Series, rets: pd.DataFrame, cols: list[str], title: str) -> go.Figure:
    fig = go.Figure()
    for i, c in enumerate(cols):
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=rets[c] * 100.0,
                mode="lines",
                name=c,
                line=dict(color=COLORS[i % len(COLORS)], width=1.0),
            )
        )
    fig.update_yaxes(title_text="Daily log return (%)")
    return _layout(fig, title)


def _rolling_vol_figure(
    dates: pd.Series, rets: pd.DataFrame, cols: list[str], title: str
) -> go.Figure:
    fig = go.Figure()
    scale = np.sqrt(TRADING_DAYS) * 100.0
    for i, c in enumerate(cols):
        sig = rolling_vol(rets[c].to_numpy(), window=ROLLING_VOL_WINDOW)
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=sig * scale,
                mode="lines",
                name=c,
                line=dict(color=COLORS[i % len(COLORS)], width=1.4),
            )
        )
    fig.update_yaxes(title_text=f"Rolling {ROLLING_VOL_WINDOW}d vol (ann. %)")
    return _layout(fig, title)


def _pnl_hist(
    pnl: np.ndarray,
    var_dollar: float,
    title: str,
    *,
    color: str | None = None,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=pnl,
            nbinsx=50,
            marker_color=color or COLORS[0],
            opacity=0.85,
            name="Simulated P&L",
        )
    )
    fig.add_vline(
        x=-var_dollar,
        line_dash="dash",
        line_color=COLORS[3],
        annotation_text=f"−VaR = {-var_dollar:,.0f}",
        annotation_position="top left",
    )
    fig.update_xaxes(title_text="P&L ($)")
    fig.update_yaxes(title_text="Frequency")
    return _layout(fig, title, height=360)


st.title("Vol-Adjusted Monte Carlo VaR")
st.markdown(
    """
    Copula-based **Monte Carlo VaR** for a stock portfolio: compare **unadjusted**
    (constant-vol margins + dependence) with **Hull–White vol-adjusted** scenarios
    that rescale each historical day to today's rolling volatility before fitting
    and simulating.
    """
)

st.sidebar.header("Data source")
mode = st.sidebar.radio(
    "Input mode",
    options=["custom", "demo"],
    format_func=lambda m: (
        "1 — Custom portfolio (Massive.com API)"
        if m == "custom"
        else "2 — Demo (AAPL, MSFT, NVDA, TSLA, META · no API)"
    ),
    index=0 if st.session_state.mode == "custom" else 1,
)
st.session_state.mode = mode

panel: pd.DataFrame | None = None
tickers: list[str] = list(DEFAULT_TICKERS)
min_date = max_date = None
date_tip = ""

if mode == "demo":
    end_default = pd.Timestamp(default_window_end()).date()
    start_default = pd.Timestamp(default_window_start(end_default.isoformat())).date()
    try:
        panel = _load_default_panel()
        meta = load_warehouse_metadata()
        if meta:
            st.caption(
                f"Warehouse: **{meta.get('panel_start')}** → **{meta.get('panel_end')}** "
                f"({meta.get('n_days')} sessions) · source: {meta.get('source', 'parquet')}"
            )
    except FileNotFoundError:
        try:
            panel = _download_demo_panel(start_default.isoformat(), end_default.isoformat())
            st.caption(
                f"Live yfinance download: **{panel['date'].min().date()}** → "
                f"**{panel['date'].max().date()}** ({len(panel)} sessions) · "
                f"tickers: {', '.join(DEFAULT_TICKERS)}"
            )
        except Exception as exc:
            st.error(f"Could not load demo prices: {exc}")
            st.info("Run `python download_data.py` or `python bootstrap_warehouse.py`.")
            st.stop()

    min_date = panel["date"].min().date()
    max_date = panel["date"].max().date()
    tickers = [t for t in DEFAULT_TICKERS if t in panel.columns]
    date_tip = f"Available data: **{min_date}** → **{max_date}**"
    st.sidebar.caption(date_tip)

else:
    st.sidebar.subheader("Massive.com API")
    api_key_input = st.sidebar.text_input(
        "API key",
        value=st.session_state.api_key,
        type="password",
        help="Free plan typically covers the last two years of daily aggregates.",
    )
    if api_key_input.strip():
        st.session_state.api_key = api_key_input.strip()
        st.session_state.api_unlocked = True
    else:
        st.session_state.api_unlocked = False

    if not st.session_state.api_unlocked:
        st.info(
            "Enter your **Massive.com** API key in the sidebar. "
            "Once provided, custom portfolio inputs appear. "
            "The free plan generally provides the **last two years** of daily price history. "
            "Or switch to **Demo** mode (no API) for AAPL / MSFT / NVDA / TSLA / META."
        )
        st.stop()

    end_default = pd.Timestamp(default_window_end()).date()
    start_default = pd.Timestamp(default_window_start(end_default.isoformat())).date()
    min_date = start_default
    max_date = end_default
    date_tip = (
        "Massive free plan: typically the **last two years** of daily data "
        f"(suggested window **{min_date}** → **{max_date}**)."
    )
    st.sidebar.caption(date_tip)

    n_stocks = st.sidebar.number_input(
        "Number of stocks",
        min_value=1,
        max_value=12,
        value=int(st.session_state.n_stocks),
        step=1,
    )
    st.session_state.n_stocks = int(n_stocks)

st.sidebar.header("Portfolio & VaR inputs")

with st.sidebar.form("run_form"):
    form_start = st.date_input(
        "Start date",
        value=min_date,
        min_value=min_date if mode == "demo" else min_date - timedelta(days=30),
        max_value=max_date,
        help=date_tip,
    )
    form_end = st.date_input(
        "End date",
        value=max_date,
        min_value=min_date if mode == "demo" else min_date - timedelta(days=30),
        max_value=max_date if mode == "demo" else max_date + timedelta(days=30),
        help=date_tip,
    )
    st.caption(date_tip)

    form_tickers: list[str] = []
    form_investments: dict[str, float] = {}
    form_margin_kinds: dict[str, str] = {}
    form_margin_dfs: dict[str, float] = {}

    if mode == "demo":
        st.markdown("**Nominal investment ($)** — negative = short")
        for t in tickers:
            form_investments[t] = st.number_input(
                t,
                value=float(DEFAULT_INVESTMENTS.get(t, 1_000_000.0)),
                step=100_000.0,
                format="%.0f",
                key=f"inv_demo_{t}",
            )
            form_tickers.append(t)
    else:
        st.markdown("**Tickers & nominal investment ($)**")
        for i in range(int(st.session_state.n_stocks)):
            c1, c2 = st.columns(2)
            with c1:
                t = (
                    st.text_input(
                        f"Ticker {i + 1}",
                        value=DEFAULT_TICKERS[i] if i < len(DEFAULT_TICKERS) else "",
                        key=f"ticker_custom_{i}",
                    )
                    .strip()
                    .upper()
                )
            with c2:
                inv = st.number_input(
                    f"Investment {i + 1}",
                    value=1_000_000.0,
                    step=100_000.0,
                    format="%.0f",
                    key=f"inv_custom_{i}",
                )
            if t:
                form_tickers.append(t)
                form_investments[t] = float(inv)

    st.markdown("**Marginal distributions**")
    for t in form_tickers:
        kind = st.selectbox(
            f"{t} margin",
            options=["normal", "t"],
            index=0,
            key=f"margin_kind_{mode}_{t}",
        )
        form_margin_kinds[t] = kind
        if kind == "t":
            form_margin_dfs[t] = float(
                st.number_input(
                    f"{t} degrees of freedom",
                    min_value=2.1,
                    max_value=100.0,
                    value=8.0,
                    step=0.5,
                    key=f"margin_df_{mode}_{t}",
                )
            )

    st.markdown("**Copula**")
    copula = st.selectbox("Copula family", options=["gaussian", "t"], index=0)
    copula_df = None
    if copula == "t":
        copula_df = float(
            st.number_input(
                "Copula degrees of freedom",
                min_value=2.1,
                max_value=100.0,
                value=8.0,
                step=0.5,
            )
        )

    horizon = st.number_input("Horizon (trading days)", min_value=1, max_value=60, value=10, step=1)
    percentile = st.number_input(
        "Percentile α (left-tail probability)",
        min_value=0.001,
        max_value=0.25,
        value=0.05,
        step=0.001,
        format="%.3f",
        help="e.g. 0.05 → 5% VaR (loss exceeded with 5% probability).",
    )
    n_sims = st.number_input(
        "Number of simulations",
        min_value=500,
        max_value=200_000,
        value=10_000,
        step=500,
    )
    seed = st.number_input("Random seed", min_value=0, max_value=10_000_000, value=42, step=1)

    submitted = st.form_submit_button("Run Monte Carlo VaR", type="primary", use_container_width=True)

if submitted:
    st.session_state.applied = {
        "mode": mode,
        "start": form_start,
        "end": form_end,
        "tickers": form_tickers,
        "investments": form_investments,
        "margin_kinds": form_margin_kinds,
        "margin_dfs": form_margin_dfs,
        "copula": copula,
        "copula_df": copula_df,
        "horizon": int(horizon),
        "percentile": float(percentile),
        "n_sims": int(n_sims),
        "seed": int(seed),
        "api_key": st.session_state.api_key,
    }

applied = st.session_state.applied
if not applied:
    st.info("Set inputs in the sidebar and click **Run Monte Carlo VaR**.")
    st.stop()

tickers = list(applied["tickers"])
investments = dict(applied["investments"])
if not tickers:
    st.error("Provide at least one ticker.")
    st.stop()
if len(tickers) != len(set(tickers)):
    st.error("Duplicate tickers are not allowed.")
    st.stop()
if pd.Timestamp(applied["start"]) > pd.Timestamp(applied["end"]):
    st.error("Start date must be on or before end date.")
    st.stop()
if sum(abs(v) for v in investments.values()) <= 0:
    st.warning("Set at least one non-zero nominal investment.")
    st.stop()

# --- Load / slice prices ---
try:
    if applied["mode"] == "demo":
        demo_panel = panel
        if demo_panel is None:
            try:
                demo_panel = _load_default_panel()
            except FileNotFoundError:
                demo_panel = _download_demo_panel(
                    default_window_start(),
                    default_window_end(),
                )
        work = slice_panel(
            demo_panel,
            tickers,
            pd.Timestamp(applied["start"]),
            pd.Timestamp(applied["end"]),
        )
    else:
        work = _fetch_custom_panel(
            tuple(tickers),
            pd.Timestamp(applied["start"]).strftime("%Y-%m-%d"),
            pd.Timestamp(applied["end"]).strftime("%Y-%m-%d"),
            applied["api_key"],
        )
except Exception as exc:
    st.error(f"Price load failed: {exc}")
    st.stop()

if len(work) < ROLLING_VOL_WINDOW + 40:
    st.error(
        f"Need more history (got {len(work)} sessions). "
        f"Extend the window past the {ROLLING_VOL_WINDOW}-day vol warm-up."
    )
    st.stop()

shares = portfolio_shares(
    work, tickers, investments, asof=pd.Timestamp(applied["end"])
)
port_value = portfolio_value_series(work, tickers, shares)
rets = asset_log_returns(work, tickers)
port_rets = portfolio_log_returns(port_value)

prices0 = {t: float(work[t].iloc[-1]) for t in tickers}
margin_specs = {
    t: MarginSpec(
        kind=applied["margin_kinds"][t],  # type: ignore[arg-type]
        df=applied["margin_dfs"].get(t),
    )
    for t in tickers
}

# --- Diagnostic plots: stocks ---
st.subheader("Stock diagnostics")
c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(
        _price_figure(
            work["date"],
            {t: work[t] for t in tickers},
            "Price series (raw)",
        ),
        use_container_width=True,
    )
with c2:
    st.plotly_chart(
        _normalized_price_figure(work["date"], work, tickers, "Price series (normalized)"),
        use_container_width=True,
    )

c3, c4 = st.columns(2)
with c3:
    st.plotly_chart(
        _return_figure(rets["date"], rets, tickers, "Daily log returns"),
        use_container_width=True,
    )
with c4:
    st.plotly_chart(
        _rolling_vol_figure(
            rets["date"],
            rets,
            tickers,
            f"Rolling {ROLLING_VOL_WINDOW}-day volatility",
        ),
        use_container_width=True,
    )

# --- Diagnostic plots: portfolio ---
st.subheader("Portfolio diagnostics")
port_panel = pd.DataFrame({"date": work["date"], "Portfolio": port_value.to_numpy()})
port_ret_df = pd.DataFrame({"date": port_rets.index, "Portfolio": port_rets.to_numpy()})

st.plotly_chart(
    _price_figure(
        port_panel["date"],
        {"Portfolio": port_panel["Portfolio"]},
        "Portfolio value",
    ),
    use_container_width=True,
)

p3, p4 = st.columns(2)
with p3:
    st.plotly_chart(
        _return_figure(port_ret_df["date"], port_ret_df, ["Portfolio"], "Portfolio daily log returns"),
        use_container_width=True,
    )
with p4:
    st.plotly_chart(
        _rolling_vol_figure(
            port_ret_df["date"],
            port_ret_df,
            ["Portfolio"],
            f"Portfolio rolling {ROLLING_VOL_WINDOW}-day volatility",
        ),
        use_container_width=True,
    )

# --- Monte Carlo ---
st.subheader("Monte Carlo VaR")
common_kw = dict(
    tickers=tickers,
    prices0=prices0,
    shares=shares,
    margin_specs=margin_specs,
    copula=applied["copula"],
    copula_df=applied["copula_df"],
    horizon=applied["horizon"],
    percentile=applied["percentile"],
    n_sims=applied["n_sims"],
    seed=applied["seed"],
)

try:
    with st.spinner("Running unadjusted Monte Carlo…"):
        unadj = run_monte_carlo_var(rets, vol_adjust=False, **common_kw)
    with st.spinner("Running vol-adjusted Monte Carlo…"):
        adj = run_monte_carlo_var(rets, vol_adjust=True, **common_kw)
except Exception as exc:
    st.error(f"Monte Carlo failed: {exc}")
    st.stop()

m1, m2, m3 = st.columns(3)
m1.metric("Portfolio value", f"${unadj.portfolio_value:,.0f}")
m2.metric("Unadjusted VaR", f"${unadj.var_dollar:,.0f}", f"{unadj.var_pct:.2f}% of |V|")
m3.metric("Vol-adjusted VaR", f"${adj.var_dollar:,.0f}", f"{adj.var_pct:.2f}% of |V|")

st.markdown("**VaR comparison**")
st.caption(
    "Standalone VaR = VaR of that position alone (sum ≠ portfolio VaR). "
    "Marginal VaR ≈ x_i × ∂VaR/∂x_i via a 1% notional bump on the same paths "
    "(Euler contributions; sum ≈ portfolio VaR)."
)
cmp = comparison_var_table(unadj, adj, tickers)
st.dataframe(
    cmp.style.format({"Unadjusted": "{:,.0f}", "Vol-adjusted": "{:,.0f}"}),
    use_container_width=True,
    hide_index=True,
)

st.markdown("**Portfolio — simulated P&L**")
h1, h2 = st.columns(2)
with h1:
    st.plotly_chart(
        _pnl_hist(unadj.pnl, unadj.var_dollar, "Unadjusted MC — portfolio P&L"),
        use_container_width=True,
    )
with h2:
    st.plotly_chart(
        _pnl_hist(adj.pnl, adj.var_dollar, "Vol-adjusted MC — portfolio P&L"),
        use_container_width=True,
    )

with st.expander("Formula — unadjusted vs vol-adjusted Monte Carlo VaR", expanded=False):
    st.markdown(
        r"""
### Setup

For each stock $i=1,\ldots,k$ let $r_{i,t}=\ln(P_{i,t}/P_{i,t-1})$ be the daily log return.
Shares are sized from nominal investments at the end-of-window prices so the
starting book value is $V_0=\sum_i n_i P_{i,0}$.

A **margin** $F_i$ (normal or Student-$t$) is chosen for each stock, and a
**copula** $C$ (Gaussian or $t$) links the uniforms $U_i=F_i(r_i)$.

Over horizon $h$, each Monte Carlo path draws $h$ i.i.d. daily joint shocks from
$(F_1,\ldots,F_k,C)$, sums them to $h$-day log returns $R_i$, and revalues:

$$
V_h=\sum_i n_i P_{i,0}\,e^{R_i},\qquad \mathrm{P\&L}=V_h-V_0.
$$

VaR at left-tail probability $\alpha$ (the **percentile** input) is the positive loss

$$
\mathrm{VaR}_\alpha=-\,q_\alpha(\mathrm{P\&L}),
$$

where $q_\alpha$ is the empirical $\alpha$-quantile of the simulated P&L.

---

### Unadjusted (constant-vol) Monte Carlo

1. Fit each margin $F_i$ directly on the **raw** historical returns $r_{i,t}$
   (normal: sample mean/σ; Student-$t$: fixed $\nu_i$, MOM scale).
2. Probability-integral transform $u_{i,t}=F_i(r_{i,t})$, then estimate the
   copula correlation from Gaussian scores $\Phi^{-1}(u_{i,t})$
   (for a $t$-copula, simulate with the chosen copula $\nu$).
3. Simulate $N$ paths of length $h$ from the fitted margins + copula.
4. Revalue the portfolio and take $-\,q_\alpha(\mathrm{P\&L})$.

This treats volatility as **constant** at the sample level: yesterday's quiet
day and last week's crisis day enter the fit with equal weight.

---

### Vol-adjusted (Hull–White) Monte Carlo

Volatility clusters, so a raw historical sample mixes high- and low-vol regimes.
The Hull–White filter rescales every day to **today's** risk level before fitting:

$$
\sigma_{i,t}=\mathrm{Std}\bigl(r_{i,t-w+1},\ldots,r_{i,t}\bigr)
\quad (w=30),\qquad
r^*_{i,t}=r_{i,t}\times\frac{\sigma_{i,T}}{\sigma_{i,t}}.
$$

1. Compute rolling $w$-day vols and form adjusted returns $r^*_{i,t}$.
2. Fit the **same** margin families and copula on $r^*$ instead of $r$.
3. Run the identical multi-step Monte Carlo and VaR quantile.

Because $\sigma_{i,T}/\sigma_{i,t}>1$ on historically quiet days (and $<1$ on
historically violent days), the filtered sample — and therefore the simulated
tails — sit in **today's** vol units. After a large recent move, vol-adjusted VaR
typically rises relative to the unadjusted estimate even though the copula and
margin *families* are unchanged.

---

### What stays the same vs what changes

| Piece | Unadjusted | Vol-adjusted |
| --- | --- | --- |
| Margins / copula families | User choice | Same choice |
| Estimation sample | Raw $r_{i,t}$ | Hull–White $r^*_{i,t}$ |
| Horizon engine | Sum of $h$ daily copula draws | Same |
| VaR definition | $-\,q_\alpha(\mathrm{P\&L})$ | Same |

Seed, $N$, $h$, and $\alpha$ are shared so the only modelling difference is the
volatility conditioning of the returns used to calibrate the Monte Carlo.

---

### Standalone vs marginal VaR

**Standalone VaR.** For each name $i$, take only that position’s simulated P&L
path $\mathrm{P\&L}_i = n_i P_{i,0}\,(e^{R_i}-1)$ and set

$$
\mathrm{VaR}_i^{\mathrm{SA}}=-\,q_\alpha(\mathrm{P\&L}_i).
$$

That is the loss quantile **as if the rest of the book did not exist** — no
diversification credit.

**Marginal (Euler) VaR.** Keep the same simulated returns. Bump notional $x_i$
by a small $\varepsilon$ (here $1\%$ of $|x_i|$), revalue the full portfolio, and
form the finite-difference sensitivity

$$
\frac{\partial\mathrm{VaR}}{\partial x_i}
\approx
\frac{\mathrm{VaR}(x+\varepsilon e_i)-\mathrm{VaR}(x)}{\varepsilon},
\qquad
\mathrm{VaR}_i^{\mathrm{M}}
=
x_i\,\frac{\partial\mathrm{VaR}}{\partial x_i}.
$$

This is the name’s **contribution** to portfolio VaR given the other positions.

**Additivity.** Because standalone figures ignore co-movement,

$$
\sum_i \mathrm{VaR}_i^{\mathrm{SA}}
\;\neq\;
\mathrm{VaR}_{\mathrm{portfolio}}
$$

in general (typically $\sum \mathrm{VaR}_i^{\mathrm{SA}} > \mathrm{VaR}$ when
positions are imperfectly correlated). For a positive-homogeneous risk measure
such as VaR of a linear book, Euler’s theorem says the marginal contributions
**should add back** to the total:

$$
\sum_i \mathrm{VaR}_i^{\mathrm{M}}
\;\approx\;
\mathrm{VaR}_{\mathrm{portfolio}}.
$$

(Monte Carlo quantile noise and the finite-difference bump mean the equality is
approximate, not exact to the cent.)
        """
    )
