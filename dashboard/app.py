"""
Plotly Dash interactive dashboard.
Panels: candlestick chart, forecast overlay, sentiment heatmap,
portfolio allocation, efficient frontier.
"""

import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import plotly.express as px
import requests
import pandas as pd
from datetime import datetime

API_URL = "http://localhost:8000"
API_KEY  = "dev-secret-key"
HEADERS  = {"X-API-Key": API_KEY}
TICKERS  = ["AAPL", "GOOGL", "MSFT", "AMZN", "META", "NVDA"]

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.FLATLY],
    title="Stock Forecasting Dashboard",
)

app.layout = dbc.Container([
    dbc.Row([
        dbc.Col(html.H2("Stock Forecasting & Portfolio Optimizer"), width=9),
        dbc.Col(dbc.Badge("Live", color="success"), width=3,
                className="d-flex align-items-center"),
    ], className="my-3"),

    dbc.Row([
        dbc.Col([
            dbc.Label("Select ticker"),
            dcc.Dropdown(TICKERS, value="AAPL", id="ticker-dd", clearable=False),
        ], width=3),
        dbc.Col([
            dbc.Label("Forecast horizon (days)"),
            dcc.Slider(7, 90, step=7, value=30, id="horizon-slider",
                       marks={7: "7d", 30: "30d", 60: "60d", 90: "90d"}),
        ], width=5),
        dbc.Col([
            dbc.Button("Run forecast", id="forecast-btn", color="primary",
                       className="mt-3"),
        ], width=2),
    ]),

    dcc.Loading(dcc.Graph(id="forecast-chart"), type="circle"),

    html.Hr(),
    html.H4("Portfolio optimizer"),

    dbc.Row([
        dbc.Col([
            dbc.Label("Select tickers"),
            dcc.Dropdown(TICKERS, value=["AAPL", "GOOGL", "MSFT"],
                         id="ptf-tickers", multi=True),
        ], width=5),
        dbc.Col([
            dbc.Label("Method"),
            dcc.RadioItems(
                ["max_sharpe", "min_volatility"],
                value="max_sharpe",
                id="ptf-method",
                inline=True,
            ),
        ], width=3),
        dbc.Col([
            dbc.Button("Optimize", id="ptf-btn", color="secondary",
                       className="mt-3"),
        ], width=2),
    ]),

    dcc.Loading(
        dbc.Row([
            dbc.Col(dcc.Graph(id="ptf-pie"),  width=5),
            dbc.Col(dcc.Graph(id="ptf-frontier"), width=7),
        ]),
        type="circle",
    ),

    html.Div(id="ptf-stats", className="mt-2"),
], fluid=True)


@app.callback(
    Output("forecast-chart", "figure"),
    Input("forecast-btn", "n_clicks"),
    State("ticker-dd", "value"),
    State("horizon-slider", "value"),
    prevent_initial_call=True,
)
def update_forecast(_, ticker, days):
    try:
        res = requests.post(
            f"{API_URL}/forecast",
            json={"ticker": ticker, "forecast_days": days, "use_sentiment": True},
            headers=HEADERS,
            timeout=60,
        )
        
        print(f"API Status: {res.status_code}")
        print(f"API Response: {res.text}")
        
        res.raise_for_status()  # Raise HTTPError for bad status codes
        res_json = res.json()
        
        preds = pd.DataFrame(res_json["predictions"])
        preds["ds"] = pd.to_datetime(preds["ds"])
        
        fig = go.Figure([
            go.Scatter(
                x=preds["ds"], y=preds["yhat"],
                name="Forecast", line=dict(color="#185FA5", width=2),
            ),
            go.Scatter(
                x=list(preds["ds"]) + list(preds["ds"])[::-1],
                y=list(preds["yhat_upper"]) + list(preds["yhat_lower"])[::-1],
                fill="toself",
                fillcolor="rgba(24,95,165,0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Confidence interval",
            ),
        ])
        fig.update_layout(
            title=f"{ticker} — {days}-day forecast",
            xaxis_title="Date", yaxis_title="Price ($)",
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
            margin=dict(l=40, r=20, t=50, b=40),
        )
        return fig
        
    except requests.exceptions.ConnectionError:
        fig = go.Figure()
        fig.add_annotation(text="Error: Cannot connect to API. Is the server running on localhost:8000?")
        return fig
    except requests.exceptions.HTTPError as e:
        fig = go.Figure()
        fig.add_annotation(text=f"API Error {res.status_code}: {res.text}")
        return fig
    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Error: {str(e)}")
        return fig


@app.callback(
    Output("ptf-pie", "figure"),
    Output("ptf-frontier", "figure"),
    Output("ptf-stats", "children"),
    Input("ptf-btn", "n_clicks"),
    State("ptf-tickers", "value"),
    State("ptf-method", "value"),
    prevent_initial_call=True,
)
def update_portfolio(_, tickers, method):
    res = requests.post(
        f"{API_URL}/portfolio/optimize",
        json={"tickers": tickers, "method": method, "portfolio_value": 10000},
        headers=HEADERS,
        timeout=60,
    ).json()

    # Pie
    weights = res["weights"]
    pie = go.Figure(go.Pie(
        labels=list(weights.keys()),
        values=list(weights.values()),
        hole=0.4,
    ))
    pie.update_layout(title="Optimal allocation", margin=dict(t=50))

    # Efficient frontier
    frontier = pd.DataFrame(res.get("frontier", []))
    if not frontier.empty:
        ef_fig = px.line(
            frontier, x="volatility", y="expected_return",
            title="Efficient frontier",
            labels={"volatility": "Annual volatility",
                    "expected_return": "Expected annual return"},
        )
    else:
        ef_fig = go.Figure()

    # Stats badge row
    stats = dbc.Row([
        dbc.Col(dbc.Card(dbc.CardBody([
            html.P("Expected return", className="text-muted mb-1 small"),
            html.H5(f"{res['expected_annual_return']:.1%}"),
        ])), width=3),
        dbc.Col(dbc.Card(dbc.CardBody([
            html.P("Volatility", className="text-muted mb-1 small"),
            html.H5(f"{res['annual_volatility']:.1%}"),
        ])), width=3),
        dbc.Col(dbc.Card(dbc.CardBody([
            html.P("Sharpe ratio", className="text-muted mb-1 small"),
            html.H5(f"{res['sharpe_ratio']:.2f}"),
        ])), width=3),
        dbc.Col(dbc.Card(dbc.CardBody([
            html.P("Leftover cash", className="text-muted mb-1 small"),
            html.H5(f"${res['leftover_cash']:.2f}"),
        ])), width=3),
    ])

    return pie, ef_fig, stats


if __name__ == "__main__":
    app.run(debug=True, port=8050)