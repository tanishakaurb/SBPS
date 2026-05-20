"""
Utility functions for BurnoutLens charts and helpers.
"""

import plotly.graph_objects as go
import pandas as pd
import numpy as np


# ── Color & Label Helpers ─────────────────────────────────────────────────────

def get_burnout_color(score: float) -> str:
    if score < 4:
        return "#22c55e"  # green
    elif score < 7:
        return "#f59e0b"  # amber
    else:
        return "#ef4444"  # red


def get_burnout_label(score: float) -> str:
    if score < 4:
        return "Low Risk"
    elif score < 7:
        return "Moderate Risk"
    else:
        return "High Risk"


def burnout_emoji(label: str) -> str:
    if "Low" in label:
        return "🌿"
    elif "Moderate" in label:
        return "⚠️"
    else:
        return "🔥"


# ── Charts ────────────────────────────────────────────────────────────────────

def create_gauge_chart(score: float) -> go.Figure:
    color = get_burnout_color(score)
    label = get_burnout_label(score)

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={
                "suffix": "/10",
                "font": {"size": 36, "color": color, "family": "Syne"},
            },
            gauge={
                "axis": {
                    "range": [0, 10],
                    "tickwidth": 1,
                    "tickcolor": "rgba(200,200,240,0.3)",
                    "tickfont": {"color": "rgba(200,200,240,0.5)", "size": 10},
                },
                "bar": {"color": color, "thickness": 0.25},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 4],  "color": "rgba(34,197,94,0.12)"},
                    {"range": [4, 7],  "color": "rgba(245,158,11,0.12)"},
                    {"range": [7, 10], "color": "rgba(239,68,68,0.12)"},
                ],
                "threshold": {
                    "line": {"color": color, "width": 3},
                    "thickness": 0.75,
                    "value": score,
                },
            },
            title={
                "text": f"<b>{label}</b>",
                "font": {"size": 14, "color": color, "family": "Syne"},
            },
        )
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=40, b=20),
        height=260,
        font={"color": "rgba(200,200,240,0.7)"},
    )
    return fig


def create_radar_chart(features: dict) -> go.Figure:
    """Normalized radar chart of key wellness dimensions."""
    dimensions = {
        "Study Load":   min(features["study_hours"] / 16, 1),
        "Sleep Quality": features["sleep_hours"] / 12,
        "Exercise":     features["exercise_days"] / 7,
        "Social Life":  min(features["social_hours"] / 20, 1),
        "Low Stress":   1 - (features["stress_level"] - 1) / 9,
        "Motivation":   (features["motivation"] - 1) / 9,
        "Support":      (features["support_system"] - 1) / 9,
        "Hobbies":      min(features["hobbies_hours"] / 15, 1),
    }

    cats = list(dimensions.keys())
    vals = [round(v * 10, 1) for v in dimensions.values()]

    fig = go.Figure(
        go.Scatterpolar(
            r=vals + [vals[0]],
            theta=cats + [cats[0]],
            fill="toself",
            fillcolor="rgba(124,58,237,0.15)",
            line=dict(color="#a78bfa", width=2),
            marker=dict(color="#a78bfa", size=6),
        )
    )

    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(
                visible=True,
                range=[0, 10],
                tickfont=dict(size=8, color="rgba(200,200,240,0.4)"),
                gridcolor="rgba(255,255,255,0.07)",
                linecolor="rgba(255,255,255,0.07)",
            ),
            angularaxis=dict(
                tickfont=dict(size=10, color="rgba(200,200,240,0.65)"),
                gridcolor="rgba(255,255,255,0.07)",
                linecolor="rgba(255,255,255,0.1)",
            ),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        margin=dict(l=40, r=40, t=30, b=30),
        height=320,
    )
    return fig


def create_trend_chart(hist_df: pd.DataFrame) -> go.Figure:
    idx = list(range(1, len(hist_df) + 1))
    colors = [get_burnout_color(s) for s in hist_df["burnout_score"]]

    fig = go.Figure()

    # Shade zones
    fig.add_hrect(y0=0, y1=4, fillcolor="rgba(34,197,94,0.05)",
                  line_width=0, annotation_text="Low Risk", annotation_position="left",
                  annotation_font=dict(color="rgba(34,197,94,0.5)", size=10))
    fig.add_hrect(y0=4, y1=7, fillcolor="rgba(245,158,11,0.05)",
                  line_width=0, annotation_text="Moderate", annotation_position="left",
                  annotation_font=dict(color="rgba(245,158,11,0.5)", size=10))
    fig.add_hrect(y0=7, y1=10, fillcolor="rgba(239,68,68,0.05)",
                  line_width=0, annotation_text="High Risk", annotation_position="left",
                  annotation_font=dict(color="rgba(239,68,68,0.5)", size=10))

    # Line
    fig.add_trace(
        go.Scatter(
            x=idx,
            y=hist_df["burnout_score"],
            mode="lines+markers",
            line=dict(color="#a78bfa", width=2.5),
            marker=dict(color=colors, size=10, line=dict(color="#0d0d1a", width=2)),
            name="Burnout Score",
            hovertemplate="Check %{x}<br>Score: %{y:.2f}<extra></extra>",
        )
    )

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            title="Assessment #",
            showgrid=False,
            color="rgba(200,200,240,0.5)",
            tickfont=dict(size=11),
        ),
        yaxis=dict(
            title="Burnout Score",
            range=[0, 10],
            showgrid=True,
            gridcolor="rgba(255,255,255,0.05)",
            color="rgba(200,200,240,0.5)",
        ),
        margin=dict(l=60, r=30, t=20, b=40),
        height=280,
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#1a1a3a", font=dict(color="white")),
    )
    return fig
