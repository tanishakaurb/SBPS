import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime

from model import BurnoutPredictor
from recommendations import get_recommendations
from utils import (
    create_gauge_chart,
    create_radar_chart,
    create_trend_chart,
    get_burnout_color,
    get_burnout_label,
    burnout_emoji,
)

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BurnoutLens · Student Wellness AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS (no external font CDN — deployment safe) ───────────────────────
st.markdown("""
<style>
html, body, [class*="css"] { font-family: 'Segoe UI', Arial, sans-serif; }

.stApp {
    background: linear-gradient(135deg, #0d0d1a 0%, #11112b 50%, #0d1a2a 100%);
    color: #e8e8f5;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0a0a1f 0%, #0d1528 100%);
    border-right: 1px solid rgba(99,102,241,0.2);
}
.hero-title {
    font-weight: 800;
    font-size: 2.4rem;
    background: linear-gradient(135deg, #a78bfa 0%, #60a5fa 50%, #34d399 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.15;
    margin-bottom: 0.2rem;
}
.hero-sub {
    font-size: 0.85rem;
    color: rgba(200,200,240,0.5);
    letter-spacing: 0.12em;
    text-transform: uppercase;
}
.metric-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 1rem 1.2rem;
    text-align: center;
}
.metric-card .label {
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: rgba(200,200,240,0.45);
    margin-bottom: 0.3rem;
}
.metric-card .value {
    font-size: 1.9rem;
    font-weight: 700;
    color: #a78bfa;
}
.section-header {
    font-weight: 700;
    font-size: 1.1rem;
    color: #e8e8f5;
    border-left: 3px solid #a78bfa;
    padding-left: 0.7rem;
    margin: 1.2rem 0 0.8rem 0;
}
.burnout-banner {
    border-radius: 18px;
    padding: 1.8rem;
    text-align: center;
    margin: 0.8rem 0;
}
.rec-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    margin: 0.4rem 0;
    border-left: 3px solid #60a5fa;
}
.rec-card .category {
    font-size: 0.62rem;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: #60a5fa;
    margin-bottom: 0.2rem;
}
.rec-card .tip { font-size: 0.88rem; color: rgba(220,220,255,0.82); }
hr { border-color: rgba(255,255,255,0.07); }
.stButton > button {
    background: linear-gradient(135deg, #7c3aed, #2563eb);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.55rem 1.5rem;
    font-weight: 600;
    font-size: 0.95rem;
    width: 100%;
}
.stButton > button:hover { opacity: 0.85; }
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Load Model (cached) ───────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Training ML model...")
def load_model():
    predictor = BurnoutPredictor()
    predictor.train()
    return predictor

predictor = load_model()

# ── Session State ─────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "prediction_made" not in st.session_state:
    st.session_state.prediction_made = False
if "result" not in st.session_state:
    st.session_state.result = None

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:0.8rem 0 0.4rem 0;'>
        <div style='font-size:2.5rem;'>🧠</div>
        <div style='font-weight:800; font-size:1.25rem;
                    background:linear-gradient(135deg,#a78bfa,#60a5fa);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>
            BurnoutLens
        </div>
        <div style='font-size:0.68rem; color:rgba(200,200,240,0.4);
                    letter-spacing:0.14em; text-transform:uppercase; margin-top:0.15rem;'>
            Student Wellness AI
        </div>
    </div><hr>
    """, unsafe_allow_html=True)

    st.markdown("<p style='font-size:0.75rem;color:rgba(200,200,240,0.45);text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.5rem;'>Your Profile</p>", unsafe_allow_html=True)
    student_name = st.text_input("Name", placeholder="Enter your name", label_visibility="collapsed")
    if not student_name:
        student_name = "Student"

    st.markdown("<p style='font-size:0.75rem;color:rgba(200,200,240,0.45);text-transform:uppercase;letter-spacing:0.1em;margin:0.8rem 0 0.4rem;'>📚 Academic</p>", unsafe_allow_html=True)
    study_hours     = st.slider("Daily Study Hours",         0, 16,  6)
    assignment_load = st.slider("Assignments per Week",      0, 20,  5)
    attendance      = st.slider("Class Attendance %",        0, 100, 75)
    exam_anxiety    = st.slider("Exam Anxiety (1–10)",       1, 10,  5)

    st.markdown("<p style='font-size:0.75rem;color:rgba(200,200,240,0.45);text-transform:uppercase;letter-spacing:0.1em;margin:0.8rem 0 0.4rem;'>😴 Lifestyle</p>", unsafe_allow_html=True)
    sleep_hours   = st.slider("Sleep Hours/Night",           2, 12,  7)
    screen_time   = st.slider("Non-study Screen Time (hrs)", 0, 10,  3)
    exercise_days = st.slider("Exercise Days/Week",          0, 7,   3)
    social_hours  = st.slider("Social Activity (hrs/week)",  0, 30,  8)

    st.markdown("<p style='font-size:0.75rem;color:rgba(200,200,240,0.45);text-transform:uppercase;letter-spacing:0.1em;margin:0.8rem 0 0.4rem;'>🧘 Wellbeing</p>", unsafe_allow_html=True)
    stress_level   = st.slider("Self-Reported Stress (1–10)",  1, 10, 5)
    motivation     = st.slider("Motivation Level (1–10)",      1, 10, 6)
    support_system = st.slider("Support System (1–10)",        1, 10, 6)
    hobbies_hours  = st.slider("Hobby Time (hrs/week)",        0, 20, 4)

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("⚡ Analyze My Burnout Risk")

# ── Collect features ──────────────────────────────────────────────────────────
features = {
    "study_hours":     study_hours,
    "assignment_load": assignment_load,
    "attendance":      attendance,
    "exam_anxiety":    exam_anxiety,
    "sleep_hours":     sleep_hours,
    "screen_time":     screen_time,
    "exercise_days":   exercise_days,
    "social_hours":    social_hours,
    "stress_level":    stress_level,
    "motivation":      motivation,
    "support_system":  support_system,
    "hobbies_hours":   hobbies_hours,
}

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div>
    <div class='hero-title'>Student Burnout<br>Prediction System</div>
    <div class='hero-sub'>AI-Powered Mental Wellness &nbsp;·&nbsp; Data Science Final Year Project</div>
</div>
""", unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# ── Run Prediction ────────────────────────────────────────────────────────────
if predict_btn:
    with st.spinner("Running ML model..."):
        result = predictor.predict(features)
        st.session_state.result = result
        st.session_state.prediction_made = True
        st.session_state.history.append({
            "timestamp":    datetime.now().strftime("%H:%M"),
            "burnout_score": result["burnout_score"],
            "label":         result["label"],
            **features,
        })

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊 Dashboard", "🔮 Prediction", "💡 Recommendations", "📈 Analytics"])

# ═══════════════════════════════════════════════════
# TAB 1 · DASHBOARD
# ═══════════════════════════════════════════════════
with tab1:
    wb_score         = round((sleep_hours / 8 * 10 + exercise_days / 7 * 10 + motivation) / 3, 1)
    academic_pressure = round((study_hours + exam_anxiety + assignment_load / 2) / 3, 1)
    lifestyle_score  = round((sleep_hours / 8 * 10 + max(0, 7 - screen_time) / 7 * 10) / 2, 1)
    social_score     = round((min(social_hours, 15) / 15 * 10 + support_system) / 2, 1)

    c1, c2, c3, c4 = st.columns(4)
    for col, lbl, val in [
        (c1, "Wellness Score",   wb_score),
        (c2, "Academic Load",    academic_pressure),
        (c3, "Lifestyle Health", lifestyle_score),
        (c4, "Social Balance",   social_score),
    ]:
        with col:
            st.markdown(
                "<div class='metric-card'>"
                f"<div class='label'>{lbl}</div>"
                f"<div class='value'>{val}</div>"
                "</div>",
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("<div class='section-header'>Life Balance Radar</div>", unsafe_allow_html=True)
        st.plotly_chart(create_radar_chart(features), use_container_width=True,
                        config={"displayModeBar": False})

    with col_b:
        st.markdown("<div class='section-header'>Daily Metrics</div>", unsafe_allow_html=True)
        cats = {
            "Study Hours":   (study_hours,   16, "#a78bfa"),
            "Sleep Hours":   (sleep_hours,   12, "#60a5fa"),
            "Exercise Days": (exercise_days, 7,  "#34d399"),
            "Social Hours":  (social_hours,  30, "#f59e0b"),
            "Screen Time":   (screen_time,   10, "#f87171"),
            "Stress Level":  (stress_level,  10, "#fb923c"),
        }
        fig_bar = go.Figure()
        for name, (val, maxv, clr) in cats.items():
            pct = round(val / maxv * 100, 1)
            fig_bar.add_trace(go.Bar(
                x=[pct], y=[name], orientation="h",
                marker=dict(color=clr, line=dict(width=0)),
                text=str(val), textposition="outside",
                textfont=dict(color="rgba(220,220,255,0.7)", size=11),
                showlegend=False,
            ))
        fig_bar.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=False, showticklabels=False, range=[0, 135], zeroline=False),
            yaxis=dict(showgrid=False, color="rgba(200,200,240,0.6)", tickfont=dict(size=11)),
            margin=dict(l=0, r=55, t=10, b=10), height=290, bargap=0.38,
        )
        st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

    st.markdown("<div class='section-header'>Risk Factor Heatmap</div>", unsafe_allow_html=True)
    risk_map = predictor.get_feature_risks(features)
    rlabels  = list(risk_map.keys())
    rvalues  = list(risk_map.values())
    fig_heat = go.Figure(go.Bar(
        x=rlabels, y=rvalues,
        marker=dict(color=rvalues,
                    colorscale=[[0, "#22c55e"], [0.5, "#f59e0b"], [1, "#ef4444"]],
                    showscale=True,
                    colorbar=dict(title="Risk", tickfont=dict(color="rgba(200,200,240,0.6)"),
                                  titlefont=dict(color="rgba(200,200,240,0.6)"))),
    ))
    fig_heat.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, color="rgba(200,200,240,0.6)", tickfont=dict(size=10)),
        yaxis=dict(showgrid=False, color="rgba(200,200,240,0.5)", title="Risk Score"),
        margin=dict(l=0, r=0, t=10, b=10), height=210,
    )
    st.plotly_chart(fig_heat, use_container_width=True, config={"displayModeBar": False})

# ═══════════════════════════════════════════════════
# TAB 2 · PREDICTION
# ═══════════════════════════════════════════════════
with tab2:
    if not st.session_state.prediction_made:
        st.markdown("""
        <div style='text-align:center;padding:3.5rem 2rem;opacity:0.45;'>
            <div style='font-size:3.5rem;'>⚡</div>
            <div style='font-size:1.1rem;font-weight:600;margin-top:0.8rem;'>
                Click "Analyze My Burnout Risk" in the sidebar
            </div>
            <div style='font-size:0.82rem;margin-top:0.4rem;'>to see your personalized prediction</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        result = st.session_state.result
        score  = result["burnout_score"]
        label  = result["label"]
        color  = get_burnout_color(score)
        emoji  = burnout_emoji(label)

        st.markdown(
            "<div class='burnout-banner' style='"
            "background:linear-gradient(135deg," + color + "22," + color + "0d);"
            "border:1px solid " + color + "44;'>"
            "<div style='font-size:2.8rem;'>" + emoji + "</div>"
            "<h2 style='color:" + color + ";margin:0.3rem 0;'>" + label + "</h2>"
            "<p style='color:rgba(220,220,255,0.7);margin:0;'>"
            "Hello <b>" + student_name + "</b> — burnout score: "
            "<b style='color:" + color + ";'>" + str(round(score, 1)) + "/10</b>"
            "</p></div>",
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("<div class='section-header'>Burnout Score Gauge</div>", unsafe_allow_html=True)
            st.plotly_chart(create_gauge_chart(score), use_container_width=True,
                            config={"displayModeBar": False})
        with col2:
            st.markdown("<div class='section-header'>Risk Breakdown</div>", unsafe_allow_html=True)
            probs      = result["probabilities"]
            pie_labels = list(probs.keys())
            pie_vals   = list(probs.values())
            fig_pie = go.Figure(go.Pie(
                labels=pie_labels, values=pie_vals, hole=0.55,
                marker=dict(colors=["#22c55e", "#f59e0b", "#ef4444"],
                            line=dict(color="#0d0d1a", width=2)),
                textfont=dict(color="white", size=11),
            ))
            fig_pie.update_layout(
                plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                legend=dict(font=dict(color="rgba(200,200,240,0.7)"), bgcolor="rgba(0,0,0,0)"),
                margin=dict(l=0, r=0, t=10, b=10), height=270,
                annotations=[dict(
                    text="<b>" + str(round(score, 1)) + "</b>",
                    x=0.5, y=0.5,
                    font=dict(size=20, color=color),
                    showarrow=False,
                )],
            )
            st.plotly_chart(fig_pie, use_container_width=True, config={"displayModeBar": False})

        st.markdown("<div class='section-header'>Feature Importance (What drives your burnout?)</div>",
                    unsafe_allow_html=True)
        import pandas as pd
        imp_df = pd.DataFrame(result["feature_importances"]).sort_values("importance", ascending=True).tail(8)
        fig_imp = go.Figure(go.Bar(
            x=imp_df["importance"].tolist(),
            y=imp_df["feature"].tolist(),
            orientation="h",
            marker=dict(color=imp_df["importance"].tolist(),
                        colorscale=[[0, "#6366f1"], [1, "#a78bfa"]]),
            text=[str(round(v, 3)) for v in imp_df["importance"].tolist()],
            textposition="outside",
            textfont=dict(color="rgba(200,200,240,0.6)", size=10),
        ))
        fig_imp.update_layout(
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
            yaxis=dict(showgrid=False, color="rgba(200,200,240,0.65)", tickfont=dict(size=11)),
            margin=dict(l=0, r=80, t=10, b=10), height=270,
        )
        st.plotly_chart(fig_imp, use_container_width=True, config={"displayModeBar": False})

# ═══════════════════════════════════════════════════
# TAB 3 · RECOMMENDATIONS
# ═══════════════════════════════════════════════════
with tab3:
    if not st.session_state.prediction_made:
        st.info("Run a prediction first to get personalized recommendations.")
    else:
        result = st.session_state.result
        recs   = get_recommendations(features, result["burnout_score"], result["label"])

        st.markdown(
            "<div style='background:rgba(167,139,250,0.08);border:1px solid rgba(167,139,250,0.2);"
            "border-radius:14px;padding:1rem 1.3rem;margin-bottom:1.2rem;'>"
            "<div style='font-weight:700;font-size:0.95rem;color:#a78bfa;'>"
            "💡 Personalized Action Plan for " + student_name + "</div>"
            "<div style='font-size:0.82rem;color:rgba(200,200,240,0.55);margin-top:0.2rem;'>"
            "Burnout score: " + str(round(result["burnout_score"], 1)) + "/10 · " + result["label"]
            + "</div></div>",
            unsafe_allow_html=True,
        )

        icons = {"Sleep": "😴", "Study": "📚", "Exercise": "🏃",
                 "Social": "🤝", "Stress": "🧘", "Screen": "📱",
                 "Nutrition": "🥗", "Mindset": "🌟"}

        for category, tips in recs.items():
            icon = icons.get(category, "💡")
            st.markdown(
                "<div class='section-header'>" + icon + " " + category + "</div>",
                unsafe_allow_html=True,
            )
            for tip in tips:
                priority = tip.get("priority", "Medium")
                p_color  = {"High": "#ef4444", "Medium": "#f59e0b", "Low": "#22c55e"}.get(priority, "#60a5fa")
                st.markdown(
                    "<div class='rec-card' style='border-left-color:" + p_color + ";'>"
                    "<div class='category' style='color:" + p_color + ";'>" + priority + " Priority</div>"
                    "<div class='tip'>" + tip["tip"] + "</div>"
                    "</div>",
                    unsafe_allow_html=True,
                )
            st.markdown("<br>", unsafe_allow_html=True)

        prod_score = min(round(10 - result["burnout_score"] + motivation / 2, 1), 10.0)
        st.markdown(
            "<div style='background:rgba(52,211,153,0.08);border:1px solid rgba(52,211,153,0.2);"
            "border-radius:14px;padding:1rem 1.3rem;'>"
            "<div style='font-weight:700;font-size:0.95rem;color:#34d399;'>"
            "🎯 Estimated Productivity Score: " + str(prod_score) + "/10</div>"
            "<div style='font-size:0.82rem;color:rgba(200,200,240,0.55);margin-top:0.2rem;'>"
            "Follow these recommendations to improve focus and academic performance.</div>"
            "</div>",
            unsafe_allow_html=True,
        )

# ═══════════════════════════════════════════════════
# TAB 4 · ANALYTICS
# ═══════════════════════════════════════════════════
with tab4:
    st.markdown("<div class='section-header'>Session History & Trend</div>", unsafe_allow_html=True)
    if not st.session_state.history:
        st.info("Make multiple predictions to see trend analysis here.")
    else:
        import pandas as pd
        hist_df = pd.DataFrame(st.session_state.history)
        st.plotly_chart(create_trend_chart(hist_df), use_container_width=True,
                        config={"displayModeBar": False})

        st.markdown("<div class='section-header'>Session Log</div>", unsafe_allow_html=True)
        display_cols = ["timestamp", "burnout_score", "label", "study_hours", "sleep_hours", "stress_level"]
        try:
            st.dataframe(
                hist_df[display_cols].style.background_gradient(
                    subset=["burnout_score"], cmap="RdYlGn_r"
                ),
                use_container_width=True, hide_index=True,
            )
        except Exception:
            st.dataframe(hist_df[display_cols], use_container_width=True, hide_index=True)

    st.markdown("<div class='section-header'>Model Information</div>", unsafe_allow_html=True)
    model_info = predictor.get_model_info()
    m1, m2, m3 = st.columns(3)
    m1.metric("Model Type",       model_info["model_type"])
    m2.metric("Training Accuracy", str(round(model_info["train_accuracy"] * 100, 1)) + "%")
    m3.metric("Test Accuracy",     str(round(model_info["test_accuracy"]  * 100, 1)) + "%")

    st.markdown("<div class='section-header'>Confusion Matrix</div>", unsafe_allow_html=True)
    cm      = model_info["confusion_matrix"]
    classes = ["Low Risk", "Moderate", "High Risk"]
    fig_cm  = go.Figure(go.Heatmap(
        z=cm, x=classes, y=classes,
        colorscale=[[0, "#0d0d2a"], [1, "#7c3aed"]],
        text=cm, texttemplate="%{text}",
        textfont=dict(color="white", size=14),
    ))
    fig_cm.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(title="Predicted", color="rgba(200,200,240,0.6)"),
        yaxis=dict(title="Actual",    color="rgba(200,200,240,0.6)"),
        margin=dict(l=0, r=0, t=10, b=10), height=290,
    )
    st.plotly_chart(fig_cm, use_container_width=True, config={"displayModeBar": False})

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center;padding:1.5rem 0 0.8rem;
            color:rgba(200,200,240,0.2);font-size:0.72rem;letter-spacing:0.08em;'>
    BURNOUTLENS · STUDENT WELLNESS AI · FINAL YEAR DATA SCIENCE PROJECT<br>
    Python · Scikit-learn · Streamlit · Plotly
</div>
""", unsafe_allow_html=True)
