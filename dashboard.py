"""
dashboard.py
------------
Interactive Plotly Dash dashboard for stock market analytics.

Panels:
  1. Price chart with technical overlays (SMA, Bollinger Bands)
  2. Volume + OBV subplot
  3. RSI / MACD momentum
  4. Correlation heatmap (universe)
  5. Portfolio efficient frontier
  6. Risk metrics summary table

Run:
    python src/dashboard.py
    Open http://localhost:8050
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import yfinance as yf
import logging
from datetime import datetime, timedelta

try:
    from dash import Dash, dcc, html, Input, Output, State, dash_table, ctx
    DASH_AVAILABLE = True
except ImportError:
    DASH_AVAILABLE = False
    print("Install dash: pip install dash")

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
#  Universe — 100+ tickers
# ─────────────────────────────────────────────

UNIVERSE_RAW = [
    # Big Tech
    "AAPL", "MSFT", "GOOGL", "GOOG", "AMZN", "NVDA", "META", "TSLA", "NFLX", "INTC",
    "AMD", "ORCL", "CSCO", "IBM", "QCOM", "TXN", "AVGO", "MU", "AMAT", "LRCX",
    "ADBE", "CRM", "NOW", "SNOW", "PLTR", "UBER", "LYFT", "ABNB", "DASH", "RBLX",
    "TWLO", "ZM", "DOCN", "NET", "DDOG", "MDB", "GTLB", "PATH", "AI", "IONQ",
    # Finance
    "JPM", "BAC", "WFC", "GS", "MS", "C", "AXP", "V", "MA", "PYPL",
    "BLK", "SCHW", "COF", "USB", "PNC", "TFC", "BK", "STT", "ALLY", "SQ",
    "HOOD", "SOFI", "AFRM", "UPST", "LC", "NU", "COIN", "MARA", "RIOT", "MSTR",
    # Healthcare
    "JNJ", "UNH", "PFE", "ABBV", "MRK", "TMO", "ABT", "DHR", "BMY", "AMGN",
    "GILD", "ISRG", "SYK", "BSX", "MDT", "CVS", "CI", "HUM", "MOH", "CNC",
    "MRNA", "BNTX", "REGN", "VRTX", "ILMN", "IQV", "ZBH", "BAX", "BDX", "EW",
    # Consumer Discretionary
    "WMT", "HD", "COST", "TGT", "LOW", "NKE", "SBUX", "MCD", "YUM", "DPZ",
    "CMG", "LULU", "TJX", "ROST", "DG", "DLTR", "KR", "EBAY", "ETSY", "W",
    "BBY", "BBWI", "PVH", "RL", "TPR", "VFC", "HBI", "UAA", "SKX", "DECK",
    # Consumer Staples
    "PG", "KO", "PEP", "PM", "MO", "MDLZ", "KHC", "GIS", "K", "CPB",
    "SJM", "CAG", "MKC", "CLX", "CHD", "CL", "EL", "REYN", "SPB", "CENT",
    # Energy
    "XOM", "CVX", "COP", "SLB", "EOG", "PXD", "MPC", "VLO", "PSX", "OXY",
    "HAL", "BKR", "DVN", "FANG", "HES", "APA", "MRO", "OVV", "WMB", "KMI",
    "LNG", "ET", "EPD", "MPLX", "PAA", "AM", "TRGP", "OKE", "DT", "NEE",
    # Industrials
    "BA", "CAT", "GE", "HON", "MMM", "UPS", "FDX", "LMT", "RTX", "NOC",
    "GD", "DE", "EMR", "ETN", "PH", "ROK", "AME", "IEX", "XYL", "CARR",
    "OTIS", "TT", "IR", "JCI", "ALLE", "SWK", "SNA", "PNR", "DOV", "ROP",
    # Materials
    "LIN", "APD", "SHW", "ECL", "DD", "DOW", "LYB", "PPG", "NEM", "FCX",
    "NUE", "STLD", "RS", "CMC", "ATI", "ALB", "LAC", "MP", "LTHM", "SQM",
    # Real Estate
    "AMT", "PLD", "CCI", "EQIX", "PSA", "EXR", "AVB", "EQR", "WY", "SPG",
    "O", "VICI", "GLPI", "MPW", "IRM", "DLR", "SBAC", "SBA", "NSA", "CUBE",
    # Utilities
    "NEE", "DUK", "SO", "D", "AEP", "XEL", "EXC", "SRE", "PPL", "ED",
    "WEC", "ES", "AWK", "CMS", "NI", "ATO", "LNT", "EVRG", "PNW", "OGE",
    # Communication Services
    "GOOGL", "META", "NFLX", "DIS", "CMCSA", "T", "VZ", "TMUS", "CHTR", "DISH",
    "PARA", "WBD", "FOX", "FOXA", "NYT", "IAC", "MATCH", "BMBL", "SNAP", "PINS",
    # ETFs
    "SPY", "QQQ", "DIA", "IWM", "VTI", "VOO", "VEA", "VWO", "GLD", "SLV",
    "TLT", "HYG", "LQD", "ARKK", "ARKG", "ARKF", "ARKW", "ARKQ", "XLK", "XLF",
    "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC", "XBI",
    # International
    "TSM", "BABA", "TCEHY", "SONY", "TM", "HMC", "NVO", "ASML", "SAP", "SHOP",
    "RY", "TD", "BNS", "BMO", "CM", "ABB", "UL", "BP", "SHEL", "TOT",
    "HSBC", "BCS", "DB", "ING", "SAN", "BBVA", "AZN", "GSK", "NVS", "ROG",
    # Indian ADRs
    "INFY", "WIT", "HDB", "IBN", "TTM", "RDY", "VEDL", "SIFY",
    # Auto
    "GM", "F", "STLA", "TM", "HMC", "RIVN", "LCID", "NIO", "LI", "XPEV",
    # Airlines & Travel
    "DAL", "UAL", "AAL", "LUV", "ALK", "JBLU", "SAVE", "EXPE", "BKNG", "MAR",
    "HLT", "H", "IHG", "RCL", "CCL", "NCLH", "MGM", "WYNN", "LVS", "CZR",
]

# Deduplicate while preserving order
UNIVERSE = list(dict.fromkeys(UNIVERSE_RAW))

COLORS = {
    "primary": "#1a56db",
    "success": "#057a55",
    "danger": "#e02424",
    "warning": "#c27803",
    "neutral": "#6b7280",
    "bg": "#f9fafb",
    "surface": "#ffffff",
}


# ─────────────────────────────────────────────
#  Data helpers
# ─────────────────────────────────────────────

def fetch(ticker: str, period: str = "2y") -> pd.DataFrame:
    df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    c = df["Close"]
    df["SMA20"] = c.rolling(20).mean()
    df["SMA50"] = c.rolling(50).mean()

    std = c.rolling(20).std()
    df["BB_upper"] = df["SMA20"] + 2 * std
    df["BB_lower"] = df["SMA20"] - 2 * std

    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["RSI"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))

    ema12 = c.ewm(span=12).mean()
    ema26 = c.ewm(span=26).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9).mean()
    df["MACD_hist"] = df["MACD"] - df["MACD_signal"]

    df["OBV"] = (np.sign(c.diff()) * df["Volume"]).fillna(0).cumsum()
    return df


# ─────────────────────────────────────────────
#  Chart builders
# ─────────────────────────────────────────────

def build_price_chart(df: pd.DataFrame, ticker: str) -> go.Figure:
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        row_heights=[0.55, 0.2, 0.25],
        vertical_spacing=0.03,
        subplot_titles=("", "Volume & OBV", "RSI"),
    )

    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"],
        name=ticker, increasing_line_color=COLORS["success"],
        decreasing_line_color=COLORS["danger"],
    ), row=1, col=1)

    for col, color, label in [
        ("SMA20", COLORS["primary"], "SMA 20"),
        ("SMA50", COLORS["warning"], "SMA 50"),
    ]:
        fig.add_trace(go.Scatter(
            x=df.index, y=df[col], name=label,
            line=dict(color=color, width=1.5),
        ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df.index, y=df["BB_upper"], name="BB Upper",
        line=dict(color=COLORS["neutral"], width=1, dash="dot"),
        showlegend=False,
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df["BB_lower"], name="BB",
        fill="tonexty", fillcolor="rgba(107,114,128,0.07)",
        line=dict(color=COLORS["neutral"], width=1, dash="dot"),
    ), row=1, col=1)

    colors_vol = [COLORS["success"] if c >= o else COLORS["danger"]
                  for c, o in zip(df["Close"], df["Open"])]
    fig.add_trace(go.Bar(
        x=df.index, y=df["Volume"], name="Volume",
        marker_color=colors_vol, opacity=0.5, showlegend=False,
    ), row=2, col=1)

    fig.add_trace(go.Scatter(
        x=df.index, y=df["OBV"], name="OBV",
        line=dict(color=COLORS["primary"], width=1.5),
    ), row=2, col=1)

    fig.add_trace(go.Scatter(
        x=df.index, y=df["RSI"], name="RSI",
        line=dict(color=COLORS["warning"], width=1.5),
    ), row=3, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color=COLORS["danger"], opacity=0.6, row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color=COLORS["success"], opacity=0.6, row=3, col=1)
    fig.add_hrect(y0=70, y1=100, fillcolor="rgba(224,36,36,0.05)", line_width=0, row=3, col=1)
    fig.add_hrect(y0=0, y1=30, fillcolor="rgba(5,122,85,0.05)", line_width=0, row=3, col=1)

    fig.update_layout(
        title=f"{ticker} — Technical Analysis",
        xaxis_rangeslider_visible=False,
        height=700,
        plot_bgcolor=COLORS["surface"],
        paper_bgcolor=COLORS["bg"],
        font=dict(family="Inter, sans-serif", size=12),
        legend=dict(orientation="h", x=0, y=1.02),
        margin=dict(l=40, r=20, t=60, b=20),
    )
    fig.update_yaxes(gridcolor="#f0f0f0")
    return fig


def build_macd_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    colors = [COLORS["success"] if v >= 0 else COLORS["danger"] for v in df["MACD_hist"]]
    fig.add_trace(go.Bar(
        x=df.index, y=df["MACD_hist"], name="MACD Histogram",
        marker_color=colors, opacity=0.7,
    ))
    fig.add_trace(go.Scatter(
        x=df.index, y=df["MACD"], name="MACD",
        line=dict(color=COLORS["primary"], width=1.5),
    ))
    fig.add_trace(go.Scatter(
        x=df.index, y=df["MACD_signal"], name="Signal",
        line=dict(color=COLORS["warning"], width=1.5),
    ))
    fig.update_layout(
        title="MACD", height=260,
        plot_bgcolor=COLORS["surface"],
        paper_bgcolor=COLORS["bg"],
        font=dict(family="Inter, sans-serif", size=12),
        legend=dict(orientation="h", x=0, y=1.08),
        margin=dict(l=40, r=20, t=50, b=20),
    )
    fig.update_yaxes(gridcolor="#f0f0f0")
    return fig


def build_correlation_heatmap(tickers: list) -> go.Figure:
    raw = yf.download(tickers, period="1y", auto_adjust=True, progress=False)["Close"]
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    returns = raw.pct_change().dropna()
    corr = returns.corr()

    fig = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.columns.tolist(),
        colorscale="RdBu",
        zmid=0, zmin=-1, zmax=1,
        text=np.round(corr.values, 2),
        texttemplate="%{text}",
        showscale=True,
        colorbar=dict(title="Correlation"),
    ))
    fig.update_layout(
        title="Return Correlation Matrix (1Y)",
        height=450,
        plot_bgcolor=COLORS["surface"],
        paper_bgcolor=COLORS["bg"],
        font=dict(family="Inter, sans-serif", size=11),
        margin=dict(l=60, r=20, t=60, b=20),
    )
    return fig


def build_efficient_frontier(tickers: list) -> go.Figure:
    raw = yf.download(tickers, period="3y", auto_adjust=True, progress=False)["Close"]
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    returns = np.log(raw / raw.shift(1)).dropna()
    mu = returns.mean().values
    cov = returns.cov().values
    n = len(tickers)

    port_ret, port_vol, port_sharpe = [], [], []
    np.random.seed(42)
    for _ in range(3000):
        w = np.random.dirichlet(np.ones(n))
        r = w @ mu * 252
        v = np.sqrt(w @ cov @ w * 252)
        port_ret.append(r)
        port_vol.append(v)
        port_sharpe.append((r - 0.05) / v)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=port_vol, y=port_ret, mode="markers",
        marker=dict(
            color=port_sharpe, colorscale="Viridis",
            size=4, opacity=0.6,
            colorbar=dict(title="Sharpe"),
        ),
        name="Monte Carlo portfolios",
    ))

    best_idx = np.argmax(port_sharpe)
    fig.add_trace(go.Scatter(
        x=[port_vol[best_idx]], y=[port_ret[best_idx]],
        mode="markers",
        marker=dict(color=COLORS["danger"], size=14, symbol="star"),
        name=f"Max Sharpe ({port_sharpe[best_idx]:.2f})",
    ))

    fig.update_layout(
        title="Efficient Frontier — Monte Carlo (3Y)",
        xaxis_title="Ann. Volatility",
        yaxis_title="Ann. Return",
        height=420,
        plot_bgcolor=COLORS["surface"],
        paper_bgcolor=COLORS["bg"],
        font=dict(family="Inter, sans-serif", size=12),
        legend=dict(x=0.02, y=0.98),
        xaxis=dict(tickformat=".0%"),
        yaxis=dict(tickformat=".0%"),
        margin=dict(l=60, r=20, t=60, b=50),
    )
    return fig


# ─────────────────────────────────────────────
#  Dash App
# ─────────────────────────────────────────────

def create_app() -> "Dash":
    app = Dash(__name__, title="Stock Analytics Dashboard")

    app.layout = html.Div(style={
        "fontFamily": "Inter, sans-serif",
        "backgroundColor": COLORS["bg"],
        "minHeight": "100vh",
    }, children=[

        # Header
        html.Div(style={
            "backgroundColor": "#1e293b",
            "padding": "20px 32px",
            "marginBottom": "24px",
        }, children=[
            html.H1("📈 Stock Market Analytics Engine", style={
                "color": "white", "margin": 0,
                "fontSize": "22px", "fontWeight": 600,
            }),
            html.P("ML-powered technical analysis & portfolio optimization", style={
                "color": "#94a3b8", "margin": "4px 0 0", "fontSize": "13px",
            }),
        ]),

        html.Div(style={"maxWidth": "1400px", "margin": "0 auto", "padding": "0 24px"}, children=[

            # ── Controls ──────────────────────────────────────────────────────
            html.Div(style={
                "display": "flex", "gap": "16px",
                "marginBottom": "24px", "alignItems": "flex-end",
                "flexWrap": "wrap",
            }, children=[

                # Searchable dropdown
                html.Div(children=[
                    html.Label("Search Stock (ticker or name)", style={
                        "fontSize": "12px", "color": "#6b7280",
                        "marginBottom": "4px", "display": "block",
                    }),
                    dcc.Dropdown(
                        id="ticker-dropdown",
                        options=[{"label": t, "value": t} for t in UNIVERSE],
                        value="AAPL",
                        clearable=False,
                        searchable=True,
                        placeholder="Type to search...",
                        style={"width": "220px"},
                    ),
                ]),

                # Period dropdown
                html.Div(children=[
                    html.Label("Period", style={
                        "fontSize": "12px", "color": "#6b7280",
                        "marginBottom": "4px", "display": "block",
                    }),
                    dcc.Dropdown(
                        id="period-dropdown",
                        options=[{"label": l, "value": v} for l, v in [
                            ("6 months", "6mo"), ("1 year", "1y"),
                            ("2 years", "2y"), ("5 years", "5y"),
                        ]],
                        value="2y",
                        clearable=False,
                        style={"width": "140px"},
                    ),
                ]),

                # Custom ticker input + Go button
                html.Div(children=[
                    html.Label("Any Custom Ticker (e.g. RELIANCE.NS, TCS.NS)", style={
                        "fontSize": "12px", "color": "#6b7280",
                        "marginBottom": "4px", "display": "block",
                    }),
                    html.Div(style={"display": "flex", "gap": "8px"}, children=[
                        dcc.Input(
                            id="custom-ticker-input",
                            type="text",
                            placeholder="e.g. RELIANCE.NS",
                            debounce=False,
                            style={
                                "width": "180px", "padding": "8px 12px",
                                "border": "1px solid #d1d5db",
                                "borderRadius": "6px", "fontSize": "14px",
                                "color": "#111827", "outline": "none",
                            },
                        ),
                        html.Button("Go", id="custom-ticker-btn", n_clicks=0, style={
                            "padding": "8px 20px",
                            "backgroundColor": "#1a56db",
                            "color": "white", "border": "none",
                            "borderRadius": "6px", "fontSize": "14px",
                            "cursor": "pointer", "fontWeight": 600,
                        }),
                    ]),
                ]),

                # Error message
                html.Div(id="custom-ticker-error", style={
                    "fontSize": "12px", "color": "#e02424",
                    "alignSelf": "center", "marginTop": "20px",
                }),
            ]),

            # ── Metric cards ──────────────────────────────────────────────────
            html.Div(id="metric-cards", style={
                "display": "flex", "gap": "12px", "marginBottom": "24px",
            }),

            # ── Price chart ───────────────────────────────────────────────────
            dcc.Graph(id="price-chart"),

            # ── MACD chart ────────────────────────────────────────────────────
            dcc.Graph(id="macd-chart", style={"marginTop": "12px"}),

            # ── Correlation + Frontier ────────────────────────────────────────
            html.Div(style={
                "display": "grid",
                "gridTemplateColumns": "1fr 1fr",
                "gap": "16px", "marginTop": "12px",
            }, children=[
                dcc.Graph(id="correlation-chart"),
                dcc.Graph(id="frontier-chart"),
            ]),

        ]),
    ])

    # ── Callbacks ─────────────────────────────────────────────────────────────

    @app.callback(
        [Output("price-chart", "figure"),
         Output("macd-chart", "figure"),
         Output("metric-cards", "children"),
         Output("custom-ticker-error", "children")],
        [Input("ticker-dropdown", "value"),
         Input("period-dropdown", "value"),
         Input("custom-ticker-btn", "n_clicks")],
        [State("custom-ticker-input", "value")],
    )
    def update_charts(ticker, period, n_clicks, custom_ticker):

        # If Go button triggered and custom input is filled — validate and use it
        if ctx.triggered_id == "custom-ticker-btn" and custom_ticker:
            ticker = custom_ticker.strip().upper()
            try:
                test = yf.download(ticker, period="5d", auto_adjust=True, progress=False)
                if test.empty:
                    empty = go.Figure()
                    return empty, empty, [], f"❌ '{ticker}' not found. Check the ticker symbol."
            except Exception:
                empty = go.Figure()
                return empty, empty, [], f"❌ Could not fetch data for '{ticker}'."

        df = fetch(ticker, period)
        df = add_indicators(df)

        price_fig = build_price_chart(df, ticker)
        macd_fig  = build_macd_chart(df)

        # Metric cards
        close    = df["Close"]
        last     = float(close.iloc[-1])
        prev     = float(close.iloc[-2])
        day_chg  = (last - prev) / prev
        ytd_start = close[close.index.year == close.index[-1].year].iloc[0]
        ytd_chg  = (last - float(ytd_start)) / float(ytd_start)
        vol      = float(close.pct_change().std() * (252 ** 0.5))
        rsi_val  = float(df["RSI"].iloc[-1])

        def card(label, value, color="#111827"):
            return html.Div(style={
                "backgroundColor": "white", "borderRadius": "10px",
                "padding": "14px 18px", "border": "1px solid #e5e7eb", "flex": "1",
            }, children=[
                html.P(label, style={
                    "fontSize": "11px", "color": "#6b7280", "margin": "0 0 4px",
                    "textTransform": "uppercase", "letterSpacing": "0.05em",
                }),
                html.P(value, style={
                    "fontSize": "20px", "fontWeight": 600, "margin": 0, "color": color,
                }),
            ])

        cards = [
            card("Last Price",    f"${last:.2f}"),
            card("Day Change",    f"{day_chg:+.2%}",
                 COLORS["success"] if day_chg >= 0 else COLORS["danger"]),
            card("YTD Return",    f"{ytd_chg:+.2%}",
                 COLORS["success"] if ytd_chg >= 0 else COLORS["danger"]),
            card("Ann. Volatility", f"{vol:.1%}"),
            card("RSI (14)",      f"{rsi_val:.1f}",
                 COLORS["danger"]  if rsi_val > 70 else
                 COLORS["success"] if rsi_val < 30 else "#111827"),
        ]

        return price_fig, macd_fig, cards, ""

    @app.callback(
        [Output("correlation-chart", "figure"),
         Output("frontier-chart",   "figure")],
        Input("ticker-dropdown", "value"),
    )
    def update_portfolio(ticker):
        corr_fig     = build_correlation_heatmap(UNIVERSE[:8])
        frontier_fig = build_efficient_frontier(UNIVERSE[:6])
        return corr_fig, frontier_fig

    return app


if __name__ == "__main__":
    if not DASH_AVAILABLE:
        print("Install dash: pip install dash")
    else:
        app = create_app()
        print("\n🚀 Dashboard running at http://localhost:8050\n")
        app.run(debug=True, port=8050)