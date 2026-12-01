"""Smart Parking Predictive Analytics · Professional Streamlit dashboard.

Reuses genuine UCI Birmingham historical labelled data for all three models,
including separate held-out predictions and verified SHAP explanations.
Historical replay uses recorded predictions. What-if requires the corresponding
model saved with scikit-learn 1.8.0.

The project is a historical research demonstration, not a live parking service.
"""

from __future__ import annotations

from html import escape
from pathlib import Path
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "model_data"

# Unified dark palette: restrained neutrals + consistent functional accents.
BG = "#101713"
SURFACE = "#1B2720"
BORDER = "#314139"
TEXT = "#F3F7F2"
MUTED = "#ACBDB0"
LIME = "#B8F36A"
TEAL = "#4CCDB7"
AMBER = "#FFBE7A"
RED = "#F28289"
BLUE = "#93B7F3"

st.set_page_config(
    page_title="Smart Parking | Predictive Analytics",
    page_icon="🅿️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """<style>
    :root {color-scheme: dark;}
    .stApp {background: #101713; color: #F3F7F2;}
    section[data-testid="stSidebar"] {background: #17211b; border-right: 1px solid #314139;}
    .block-container {max-width: 1550px; padding: 1.5rem 2.1rem 3.5rem;}
    h1, h2, h3 {color: #F3F7F2 !important; letter-spacing: -0.02em;}
    h1 {font-size: clamp(1.85rem, 3.2vw, 2.7rem) !important; line-height: 1.2 !important;}
    h2 {font-size: clamp(1.35rem, 2.1vw, 1.8rem) !important;}
    h3 {font-size: clamp(1.08rem, 1.7vw, 1.35rem) !important;}
    [data-testid="stCaptionContainer"] {color: #ACBDB0;}
    [data-testid="stHorizontalBlock"] {gap: 1.15rem;}
    [data-testid="stTabs"] [data-baseweb="tab-list"] {gap: 0.35rem; border-bottom: 1px solid #314139;}
    [data-testid="stTabs"] [data-baseweb="tab"] {font-weight: 650; font-size: 0.92rem; padding: 0.65rem 1rem;}
    [data-testid="stTabs"] [aria-selected="true"] {color: #B8F36A !important;}
    [data-testid="stDataFrame"] {border: 1px solid #314139; border-radius: 12px; overflow: hidden;}
    .stButton>button, .stDownloadButton>button {background: #B8F36A; color: #152015; border: none; border-radius: 9px; font-weight: 700;}
    .stAlert {border-radius: 11px;}
    [data-testid="stExpander"] {border: 1px solid #314139; border-radius: 12px;}
    .app-kicker {color: #B8F36A; font-weight: 760; font-size: 0.78rem; letter-spacing: 0.12em; text-transform: uppercase; margin-bottom: 0.42rem;}
    .hero-heading {font-size: clamp(1.8rem, 3.25vw, 2.8rem); line-height: 1.18; font-weight: 790; letter-spacing: -0.032em; color: #F3F7F2; margin: 0;}
    .hero-sub {color: #ACBDB0; line-height: 1.6; font-size: 0.98rem; margin: 0.75rem 0 1.2rem; max-width: 850px;}
    .kpi-grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(186px, 1fr)); gap: 14px; margin: 15px 0 18px;}
    .kpi-card {background: #1B2720; border: 1px solid #314139; border-radius: 15px; padding: 19px 20px; min-width: 0; box-sizing: border-box;}
    .kpi-accent {height: 3px; width: 28px; border-radius: 99px; background: #4CCDB7; margin-bottom: 14px;}
    .kpi-label {font-size: 0.81rem; font-weight: 660; line-height: 1.35; color: #ACBDB0; margin-bottom: 7px;}
    .kpi-value {color: #F3F7F2; font-size: clamp(1.36rem, 2vw, 1.84rem); line-height: 1.15; font-weight: 780; overflow-wrap: break-word;}
    .kpi-unit {font-size: 0.76rem; color: #ACBDB0; margin-top: 5px; line-height: 1.4;}
    .kpi-card.highlight {border-color: #5B7850; background: #203024;}
    .kpi-card.highlight .kpi-value {color: #B8F36A;}
    .kpi-card.warn .kpi-value {color: #FFBE7A;}
    .section-title {font-size: clamp(1.03rem, 1.7vw, 1.22rem); line-height: 1.35; font-weight: 770; color: #F3F7F2; margin: 17px 0 9px;}
    .section-sub {font-size: 0.82rem; color: #ACBDB0; margin: -2px 0 12px;}
    .note-card {background: #1B2720; border: 1px solid #314139; border-radius: 12px; padding: 17px 19px; color: #CAD9CD; line-height: 1.55; margin: 10px 0;}
    .note-card strong {color: #F3F7F2;}
    .mini-pill {display:inline-block; color: #B8F36A; background: #27392B; border:1px solid #395A36; border-radius: 99px; padding: 5px 12px; font-size: 0.77rem; font-weight: 700; margin: 0 6px 4px 0;}
    .brand-footer {font-size: 0.81rem; color: #ACBDB0; padding: 21px 0 4px; text-align: center; border-top: 1px solid #314139; margin-top: 26px;}
    @media (max-width: 850px) {
      .block-container {padding: 1.1rem 1rem 2rem;}
      .kpi-grid {grid-template-columns: repeat(auto-fit, minmax(156px, 1fr)); gap: 10px;}
      .kpi-card {padding: 15px;}
    }
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_evidence():
    required = [
        "model_card_multimodel.json", "heldout_test_predictions_multimodel.csv", "test_regression_metrics.csv",
        "test_nearly_full_metrics.csv", "training_location_metadata.csv",
        "shap_case_explanations_all_models.csv",
    ]
    missing = [name for name in required if not (DATA / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing project evidence: {', '.join(missing)}")
    card = json.loads((DATA / "model_card_multimodel.json").read_text())
    replay = pd.read_csv(DATA / "heldout_test_predictions_multimodel.csv", parse_dates=["LastUpdated", "observed_target_time"])
    reg = pd.read_csv(DATA / "test_regression_metrics.csv")
    classifications = pd.read_csv(DATA / "test_nearly_full_metrics.csv")
    locations = pd.read_csv(DATA / "training_location_metadata.csv")
    shap_cases = pd.read_csv(DATA / "shap_case_explanations_all_models.csv")
    return card, replay, reg, classifications, locations, shap_cases


MODEL_FILES = {
    "Linear Regression": "model_linear_regression.joblib",
    "Random Forest": "model_random_forest.joblib",
    "Gradient Boosting": "model_gradient_boosting.joblib",
}


def model_slug(name):
    return name.lower().replace(" ", "_")


@st.cache_resource(show_spinner=False)
def load_trained_model(name):
    import joblib
    # Only load models from this project's own verified training run.
    if name not in MODEL_FILES:
        raise ValueError(f"Unknown forecasting model: {name}")
    return joblib.load(DATA / MODEL_FILES[name])


def make_chart(fig, height=385, show_legend=False, bottom_margin=48, left_margin=52, right_margin=25):
    """Charts have NO embedded title: a separate Streamlit header avoids overlap."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(color=TEXT, size=12),
        height=height,
        margin=dict(l=left_margin, r=right_margin, t=24, b=bottom_margin),
        hovermode="x unified",
        showlegend=show_legend,
        legend=dict(
            orientation="h", x=0, xanchor="left",
            y=-0.23, yanchor="top",
            font=dict(color=MUTED, size=12),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_xaxes(showgrid=True, gridcolor=BORDER, zeroline=False, tickfont=dict(color=MUTED))
    fig.update_yaxes(showgrid=True, gridcolor=BORDER, zeroline=False, tickfont=dict(color=MUTED))
    return fig


def occupancy_chart(site, model_name):
    s = site.sort_values("observed_target_time")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=s.observed_target_time, y=s.target_occupancy_1h,
        name="Actual occupancy", mode="lines+markers",
        line=dict(color=TEAL, width=2.6), marker=dict(size=3),
    ))
    fig.add_trace(go.Scatter(
        x=s.observed_target_time, y=s["prediction_" + model_slug(model_name)],
        name="Predicted occupancy", mode="lines",
        line=dict(color=LIME, width=2.4, dash="dash"),
    ))
    fig.update_yaxes(title="Occupied spaces")
    return make_chart(fig, height=425, show_legend=True, bottom_margin=92)


def error_chart(site, model_name):
    s = site.sort_values("observed_target_time")
    fig = go.Figure(go.Scatter(
        x=s.observed_target_time, y=s["absolute_error_" + model_slug(model_name)],
        name="Absolute error", mode="markers",
        marker=dict(color=AMBER, size=6, opacity=0.85),
        hovertemplate="%{y:,.1f} spaces<extra></extra>",
    ))
    fig.update_yaxes(title="Absolute error (spaces)")
    return make_chart(fig, height=370)


def model_comparison_chart(reg, model_name):
    s = reg.sort_values("MAE (spaces)", ascending=False)
    fig = go.Figure(go.Bar(
        x=s["MAE (spaces)"], y=s.Model, orientation="h",
        marker_color=[LIME if name == model_name else "#62827A" for name in s.Model],
        text=[f"{v:.1f}" for v in s["MAE (spaces)"]],
        textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.2f} spaces<extra></extra>",
    ))
    fig.update_xaxes(title="MAE (spaces; lower is better)", range=[0, float(s["MAE (spaces)"].max()) * 1.28])
    fig.update_yaxes(showgrid=False)
    return make_chart(fig, height=365, left_margin=155, bottom_margin=55, right_margin=50)


def classification_confusion_chart(replay, model_name):
    actual = replay.actual_nearly_full.astype(int)
    pred = replay["predicted_nearly_full_" + model_slug(model_name)].astype(int)
    tn = int(((actual == 0) & (pred == 0)).sum())
    fp = int(((actual == 0) & (pred == 1)).sum())
    fn = int(((actual == 1) & (pred == 0)).sum())
    tp = int(((actual == 1) & (pred == 1)).sum())
    fig = go.Figure(go.Heatmap(
        z=[[tn, fp], [fn, tp]],
        x=["Not nearly full", "Nearly full"],
        y=["Not nearly full", "Nearly full"],
        text=[[tn, fp], [fn, tp]],
        texttemplate="%{text}", textfont=dict(size=21),
        colorscale=[[0, "#293C32"], [1, "#B8F36A"]],
        showscale=False, hovertemplate="%{z} observations<extra></extra>",
    ))
    fig.update_yaxes(title="Actual", autorange="reversed", showgrid=False)
    fig.update_xaxes(title="Predicted", showgrid=False)
    return make_chart(fig, height=365, bottom_margin=60)


def shap_attribution_chart(row):
    """Use VERIFIED six-feature SHAP contributions, not label-crowded image."""
    cols = [col for col in row.index if str(col).startswith("SHAP: ")]
    s = pd.Series({col.replace("SHAP: ", ""): float(row[col]) for col in cols})
    s = s.sort_values(key=lambda x: abs(x), ascending=True)
    fig = go.Figure(go.Bar(
        x=s.to_numpy(),
        y=s.index.tolist(),
        orientation="h",
        marker_color=[TEAL if x >= 0 else AMBER for x in s],
        text=[f"{x:+,.1f}" for x in s],
        textposition="outside",
        cliponaxis=False,
        hovertemplate="%{y}<br>Contribution: %{x:+,.2f} spaces<extra></extra>",
    ))
    largest = max(1, float(np.max(np.abs(s.to_numpy()))))
    fig.update_xaxes(
        title="Change in predicted occupancy (spaces)",
        range=[min(-largest * 0.32, float(s.min()) * 1.7), float(s.max()) + largest * 0.24],
        zeroline=True, zerolinecolor="#637A66", zerolinewidth=1.5,
    )
    fig.update_yaxes(showgrid=False, automargin=True)
    return make_chart(fig, height=405, left_margin=205, right_margin=65, bottom_margin=65)


def workflow_chart():
    steps = ["Dataset", "Clean data", "One-hour targets", "Time-based split",
             "Train 3 models", "Held-out comparison", "Model-specific SHAP"]
    fig = go.Figure(go.Sankey(
        orientation="h", arrangement="snap",
        node=dict(
            pad=20, thickness=18, label=steps,
            color=[TEAL, TEAL, TEAL, BLUE, BLUE, LIME, LIME],
            line=dict(color=BORDER, width=1),
            hovertemplate="%{label}<extra></extra>",
        ),
        link=dict(
            source=list(range(6)), target=list(range(1, 7)), value=[1] * 6,
            color=["#24594C", "#24594C", "#364D6A", "#364D6A", "#49643A", "#49643A"],
        ),
    ))
    fig.update_layout(font=dict(size=12, color=TEXT))
    return make_chart(fig, height=265)


def kpi_grid(items):
    blocks = []
    for item in items:
        variant = item.get("variant", "")
        accent = item.get("accent", TEAL)
        blocks.append(
            f'<div class="kpi-card {escape(variant)}">'
            f'<div class="kpi-accent" style="background:{escape(accent)}"></div>'
            f'<div class="kpi-label">{escape(str(item["label"]))}</div>'
            f'<div class="kpi-value">{escape(str(item["value"]))}</div>'
            f'<div class="kpi-unit">{escape(str(item.get("unit", "")))}</div>'
            '</div>'
        )
    st.markdown('<div class="kpi-grid">' + ''.join(blocks) + '</div>', unsafe_allow_html=True)


def section_title(title, sub=None):
    st.markdown(f'<div class="section-title">{escape(title)}</div>', unsafe_allow_html=True)
    if sub:
        st.markdown(f'<div class="section-sub">{escape(sub)}</div>', unsafe_allow_html=True)


try:
    card, replay, regression, classification, sites, shap_cases = load_evidence()
except Exception as exc:
    st.error(f"Could not load verified project evidence: {exc}")
    st.stop()

# Page header with consistent hierarchy.
st.markdown(
    '<div class="app-kicker">Applied Machine Learning · Parking Analytics</div>'
    '<div class="hero-heading">Smart Parking Prediction Dashboard</div>'
    '<div class="hero-sub">Explore one-hour parking forecasts, compare evaluated models, '
    'and understand predictions using feature-level explanations.</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<span class="mini-pill">Three supervised regression models</span>'
    '<span class="mini-pill">Chronological held-out evidence</span>'
    '<span class="mini-pill">One-hour forecast</span>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### 🅿️ Prediction controls")
    selected_model = st.selectbox(
        "Machine learning model", ["Random Forest", "Gradient Boosting", "Linear Regression"],
        index=0, help="Change this to update historical forecasts, what-if predictions, performance charts and SHAP explanations."
    )
    st.caption("Random Forest is the validation-selected default; you can explore all three fitted regressors.")
    mode = st.radio("Dashboard mode", ["Historical replay", "What-if prediction"], index=0)
    st.caption("Replay uses genuine held-out 2016 predictions. What-if mode uses manually supplied current occupancy.")
    historical_sites = sorted(replay.SystemCodeNumber.astype(str).unique().tolist())
    supported_sites = sorted(sites.SystemCodeNumber.astype(str).unique().tolist())

    if mode == "Historical replay":
        site = st.selectbox("Car park", historical_sites)
        records = replay[replay.SystemCodeNumber.astype(str) == site].sort_values("LastUpdated").reset_index(drop=True)
        index = st.slider("Historical observation", 0, len(records) - 1, 0)
        record = records.iloc[index]
        cap = float(record.Capacity)
        current = float(record.Occupancy)
        predicted = float(record["prediction_" + model_slug(selected_model)])
        actual = float(record.target_occupancy_1h)
        st.caption(f"Input: {record.LastUpdated:%d %b %Y, %H:%M}")
        st.caption(f"Observed target: {record.observed_target_time:%d %b %Y, %H:%M}")
    else:
        site = st.selectbox("Car park", supported_sites)
        records = replay[replay.SystemCodeNumber.astype(str) == site].sort_values("LastUpdated").reset_index(drop=True)
        if records.empty:
            st.caption("This training location has no held-out test observations. Historical charts will be unavailable for this location.")
        info = sites.loc[sites.SystemCodeNumber.astype(str) == site].iloc[0]
        cap = float(info.Capacity)
        test_date = st.date_input("Example date", value=pd.Timestamp("2016-12-09").date())
        hour = st.slider("Hour", 8, 16, 11)
        minute = st.select_slider("Minute", [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55], value=0)
        current = st.number_input(
            "Current occupied spaces (manual input)",
            min_value=0.0, max_value=cap,
            value=float(np.clip(info.example_current_occupancy, 0, cap)), step=1.0,
        )
        actual = None
        features = pd.DataFrame([{
            "SystemCodeNumber": site, "Capacity": cap,
            "hour": hour + minute / 60,
            "day_of_week": pd.Timestamp(test_date).dayofweek,
            "month": pd.Timestamp(test_date).month,
            "Occupancy": current,
        }])
        predicted = None
        try:
            model = load_trained_model(selected_model)
            predicted = float(np.clip(model.predict(features[card["features"]])[0], 0, cap))
        except Exception as exc:
            st.error("Saved model unavailable. Historical replay still works; install the included requirements (scikit-learn 1.8.0).")
            with st.expander("Model loading details"):
                st.code(str(exc))

    st.divider()
    st.caption(f"Training: {card['train_rows']:,} · Validation: {card['validation_rows']:,} · Test: {card['test_rows']:,}")
    st.caption("All three models used the same features and chronological partitions.")

st.markdown(f'<span class="mini-pill">Selected model: {escape(selected_model)}</span>', unsafe_allow_html=True)
selected_metric = regression.loc[regression.Model == selected_model].iloc[0]
st.caption(f"Held-out evaluation for {selected_model}: MAE {selected_metric['MAE (spaces)']:.2f} spaces · "
           f"RMSE {selected_metric['RMSE (spaces)']:.2f} · R² {selected_metric['R²']:.4f}")

if predicted is not None:
    available = max(0.0, cap - predicted)
    occupancy_pct = 100 * predicted / cap if cap else 0.0
    nearly_full = occupancy_pct >= 90
    kpi_grid([
        dict(label="Current occupied", value=f"{current:,.0f}", unit="spaces at input time"),
        dict(label="Predicted occupied", value=f"{predicted:,.1f}", unit="spaces one hour later", accent=BLUE),
        dict(label="Estimated available", value=f"{available:,.1f}", unit="predicted vacant spaces", variant="highlight", accent=LIME),
        dict(label="Predicted occupancy", value=f"{occupancy_pct:.1f}%", unit=f"of {cap:,.0f} capacity", accent=TEAL),
        dict(label="Parking status", value="Nearly full" if nearly_full else "Available",
             unit="90% occupancy threshold", variant="warn" if nearly_full else "highlight",
             accent=AMBER if nearly_full else LIME),
    ])
    st.progress(min(1., max(0., occupancy_pct / 100)), text=f"Predicted occupancy: {occupancy_pct:.1f}%")
    if mode == "Historical replay":
        st.caption(f"**Actual observed one hour later:** {actual:,.0f} occupied spaces · **Absolute error:** {abs(predicted - actual):,.1f} spaces")
    else:
        st.info("What-if predictions use manually entered current occupancy. They are illustrative, not live 2026 forecasts.")
else:
    st.warning("Historical evaluation is available, but what-if inference needs the compatible saved model.")

# Independent tabs reduce visual crowding and keep professional hierarchy.
overview_tab, performance_tab, shap_tab, workflow_tab = st.tabs([
    "📈 Occupancy overview", "📊 Model comparison", "🧠 Model-specific SHAP", "🧭 Workflow & evidence"
])

with overview_tab:
    if records.empty:
        st.info("No held-out historical records exist for this selected location. Choose a location available in historical replay to view the charts.")
    else:
        section_title("Actual vs predicted occupancy", "Held-out test predictions for the selected car park.")
        st.plotly_chart(occupancy_chart(records, selected_model), use_container_width=True, key="timeline")
        section_title("Prediction errors over time", "Large points indicate forecasts with higher absolute error.")
        st.plotly_chart(error_chart(records, selected_model), use_container_width=True, key="error")

with performance_tab:
    col_model, col_conf = st.columns([1.05, 1], gap="large")
    with col_model:
        section_title("Regression model comparison", "MAE in parking spaces — smaller values indicate lower average error.")
        st.plotly_chart(model_comparison_chart(regression, selected_model), use_container_width=True, key="compare")
    with col_conf:
        section_title("Nearly-full confusion matrix", "Derived from predicted occupancy using a 90% threshold.")
        st.plotly_chart(classification_confusion_chart(replay, selected_model), use_container_width=True, key="confusion")
    section_title(f"Verified held-out test metrics · {selected_model}")
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Regression · one-hour occupancy forecasts**")
        st.dataframe(
            regression.style.format({"MAE (spaces)": "{:.2f}", "RMSE (spaces)": "{:.2f}", "R²": "{:.4f}"}),
            hide_index=True, use_container_width=True,
        )
    with right:
        st.markdown("**Classification-style evaluation · nearly full ≥90%**")
        st.dataframe(
            classification.style.format({col: "{:.2%}" for col in ["Accuracy", "Precision", "Recall", "F1"]}),
            hide_index=True, use_container_width=True,
        )
    st.caption("All metrics use the same held-out examples. Nearly-full predictions are thresholded regressions (≥90% occupancy), not independently trained classifiers.")

with shap_tab:
    section_title(f"Why did {selected_model} predict this occupancy?",
                  "Two separately verified historical explanations per algorithm. These are not explanations of a new what-if input.")
    case = st.selectbox(
        "Choose a prediction to explain", [1, 2],
        format_func=lambda i: "Case 1 · Largest absolute error" if i == 1 else "Case 2 · Smallest absolute error",
    )
    matching = shap_cases.loc[(shap_cases.Model == selected_model) & (shap_cases.case == case)]
    if matching.empty:
        st.error("The selected explanation was not found in the genuine evidence.")
    else:
        r = matching.iloc[0]
        raw = float(r["raw_model_prediction"])
        clipped = float(r["capacity_clipped_prediction"])
        base = float(r["shap_base_value"])
        total = float(r["shap_sum_plus_base"])
        st.markdown(
            f'<div class="note-card"><strong>Parking site:</strong> {escape(str(r["location"]))}'
            f' &nbsp;·&nbsp; <strong>Input:</strong> {escape(str(r["input_timestamp"]))}'
            '</div>', unsafe_allow_html=True,
        )
        col_plot, col_context = st.columns([1.65, 1], gap="large")
        with col_plot:
            section_title("SHAP feature contributions", "Teal increases occupancy prediction; amber decreases it.")
            st.plotly_chart(shap_attribution_chart(r), use_container_width=True, key="shap_bar")
        with col_context:
            section_title("Prediction summary")
            kpi_grid([
                dict(label="Actual occupied", value=f"{float(r['actual_future_occupancy']):,.1f}", unit="spaces"),
                dict(label="Raw model output", value=f"{raw:,.1f}", unit="spaces", accent=BLUE),
                dict(label="Capacity-adjusted", value=f"{clipped:,.1f}", unit="spaces", accent=LIME),
                dict(label="Absolute error", value=f"{float(r['absolute_error_clipped']):,.1f}", unit="spaces", accent=AMBER),
            ])
        st.markdown(
            '<div class="note-card">'
            f'<strong>SHAP calculation:</strong> baseline {base:,.2f} + feature contributions = {total:,.2f} spaces. '
            f'<strong>Raw model prediction:</strong> {raw:,.2f} spaces. '
            'Explanations apply to the raw model output; the displayed occupancy may be clipped to capacity.'
            '</div>', unsafe_allow_html=True,
        )
        st.caption("SHAP describes how features contribute to this model prediction. It does not establish causation or guarantee fairness.")
        with st.expander("View independently saved SHAP evidence chart"):
            figure = DATA / f"fig_shap_{model_slug(selected_model)}_case_{case}.png"
            if figure.is_file():
                st.image(str(figure), caption=f"Saved SHAP values for {selected_model}, case {case}.", use_container_width=True)
            else:
                st.caption("Use the interactive contribution chart above as model-specific SHAP evidence.")

with workflow_tab:
    section_title("Machine learning workflow", "Hover over each stage to trace the project pipeline.")
    st.plotly_chart(workflow_chart(), use_container_width=True, key="workflow")
    section_title("Export evidence")
    st.download_button(
        "Download selected car park’s test predictions (CSV)",
        data=records.to_csv(index=False).encode("utf-8"),
        file_name="smart_parking_" + "".join(c if c.isalnum() or c in "-_" else "_" for c in site) + ".csv",
        mime="text/csv",
    )
    st.markdown(
        '<div class="note-card"><strong>Study limitations:</strong> Data originate from UK car parks '
        'in 2016; there are no live parking sensors. Forecasts require a current occupancy input. '
        'Some sites have large prediction errors, and one held-out site was absent from the training data. '
        'The project does not demonstrate performance in New Zealand or measured environmental savings.</div>',
        unsafe_allow_html=True,
    )
    st.caption("Retrained from the same real Practical 1 labelled data under scikit-learn 1.8.0. Disclose AI coding assistance according to the course policy.")

st.markdown('<div class="brand-footer">Developed by ChatGPT</div>', unsafe_allow_html=True)
