"""Streamlit Dashboard & Live Predictor for Yelp 5-Class Sequence Model Comparison."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Yelp Sequence Models: Scratch vs PyTorch",
    page_icon="⭐",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Exact benchmark results recorded from both notebooks (50,000 test reviews)
# ---------------------------------------------------------------------------
TEST_RESULTS = pd.DataFrame(
    [
        # PyTorch Built-In (dl-seq-model-comparison.ipynb, 10 epochs)
        {"Suite": "PyTorch Built-In (10 ep)", "Model": "RNN", "Context": "Unidirectional", "Total Params": 3_906_693, "Encoder Params": 66_693, "Acc (%)": 54.31, "Macro-F1": 0.5374, "MAE": 0.574, "±1 Star (%)": 91.54, "Epoch (s)": 79.6, "Peak Mem (MB)": 205.1},
        {"Suite": "PyTorch Built-In (10 ep)", "Model": "LSTM", "Context": "Unidirectional", "Total Params": 4_104_837, "Encoder Params": 264_837, "Acc (%)": 65.91, "Macro-F1": 0.6581, "MAE": 0.384, "±1 Star (%)": 96.81, "Epoch (s)": 82.5, "Peak Mem (MB)": 316.3},
        {"Suite": "PyTorch Built-In (10 ep)", "Model": "GRU", "Context": "Unidirectional", "Total Params": 4_038_789, "Encoder Params": 198_789, "Acc (%)": 66.03, "Macro-F1": 0.6587, "MAE": 0.383, "±1 Star (%)": 96.82, "Epoch (s)": 80.0, "Peak Mem (MB)": 322.2},
        {"Suite": "PyTorch Built-In (10 ep)", "Model": "TRANSFORMER", "Context": "Bidirectional (Self-Attn)", "Total Params": 4_105_861, "Encoder Params": 265_861, "Acc (%)": 60.01, "Macro-F1": 0.5926, "MAE": 0.484, "±1 Star (%)": 93.91, "Epoch (s)": 150.4, "Peak Mem (MB)": 720.6},
        # From-Scratch (dl-seq-model-comparison_scratch.ipynb, 6 epochs)
        {"Suite": "From-Scratch (6 ep)", "Model": "RNN", "Context": "Unidirectional", "Total Params": 3_906_437, "Encoder Params": 66_437, "Acc (%)": 52.67, "Macro-F1": 0.5157, "MAE": 0.601, "±1 Star (%)": 90.76, "Epoch (s)": 780.4, "Peak Mem (MB)": 238.4},
        {"Suite": "From-Scratch (6 ep)", "Model": "LSTM", "Context": "Unidirectional", "Total Params": 4_103_813, "Encoder Params": 263_813, "Acc (%)": 65.08, "Macro-F1": 0.6494, "MAE": 0.398, "±1 Star (%)": 96.45, "Epoch (s)": 1343.4, "Peak Mem (MB)": 463.9},
        {"Suite": "From-Scratch (6 ep)", "Model": "GRU", "Context": "Unidirectional", "Total Params": 4_038_789, "Encoder Params": 198_789, "Acc (%)": 65.21, "Macro-F1": 0.6504, "MAE": 0.395, "±1 Star (%)": 96.57, "Epoch (s)": 1356.1, "Peak Mem (MB)": 494.4},
        {"Suite": "From-Scratch (6 ep)", "Model": "TRANSFORMER", "Context": "Bidirectional (Self-Attn)", "Total Params": 4_105_861, "Encoder Params": 265_861, "Acc (%)": 59.69, "Macro-F1": 0.5891, "MAE": 0.489, "±1 Star (%)": 93.81, "Epoch (s)": 240.6, "Peak Mem (MB)": 1883.1},
    ]
)

EPOCH_CURVES = {
    "PyTorch Built-In (10 ep)": {
        "RNN": {
            "val_acc": [0.4085, 0.4594, 0.4784, 0.4952, 0.5097, 0.5296, 0.5359, 0.5330, 0.5452, 0.5432],
            "val_mae": [0.938, 0.729, 0.685, 0.670, 0.626, 0.597, 0.584, 0.596, 0.570, 0.571],
            "train_acc": [0.3386, 0.4244, 0.4537, 0.4762, 0.4901, 0.5010, 0.5130, 0.5218, 0.5298, 0.5335],
        },
        "LSTM": {
            "val_acc": [0.5447, 0.6134, 0.6424, 0.6456, 0.6565, 0.6610, 0.6621, 0.6627, 0.6642, 0.6639],
            "val_mae": [0.583, 0.445, 0.408, 0.406, 0.390, 0.382, 0.382, 0.381, 0.378, 0.378],
            "train_acc": [0.4401, 0.5762, 0.6188, 0.6363, 0.6460, 0.6550, 0.6606, 0.6646, 0.6679, 0.6684],
        },
        "GRU": {
            "val_acc": [0.5758, 0.6254, 0.6452, 0.6488, 0.6604, 0.6629, 0.6636, 0.6652, 0.6665, 0.6663],
            "val_mae": [0.523, 0.444, 0.409, 0.407, 0.385, 0.381, 0.381, 0.378, 0.376, 0.377],
            "train_acc": [0.4571, 0.6016, 0.6292, 0.6432, 0.6526, 0.6594, 0.6660, 0.6697, 0.6727, 0.6736],
        },
        "TRANSFORMER": {
            "val_acc": [0.5641, 0.5804, 0.5842, 0.5944, 0.5987, 0.5988, 0.6023, 0.6017, 0.6011, 0.6015],
            "val_mae": [0.543, 0.515, 0.510, 0.491, 0.484, 0.486, 0.480, 0.482, 0.483, 0.482],
            "train_acc": [0.4550, 0.5680, 0.5850, 0.5944, 0.6010, 0.6063, 0.6107, 0.6128, 0.6163, 0.6156],
        },
    },
    "From-Scratch (6 ep)": {
        "RNN": {
            "val_acc": [0.4032, 0.4700, 0.4830, 0.5209, 0.5200, 0.5297],
            "val_mae": [0.826, 0.725, 0.671, 0.622, 0.615, 0.597],
            "train_acc": [0.3487, 0.4374, 0.4691, 0.4952, 0.5128, 0.5250],
        },
        "LSTM": {
            "val_acc": [0.5939, 0.6306, 0.6458, 0.6501, 0.6520, 0.6539],
            "val_mae": [0.488, 0.428, 0.402, 0.400, 0.397, 0.395],
            "train_acc": [0.4786, 0.5995, 0.6268, 0.6413, 0.6496, 0.6537],
        },
        "GRU": {
            "val_acc": [0.5962, 0.6395, 0.6490, 0.6525, 0.6565, 0.6574],
            "val_mae": [0.481, 0.412, 0.399, 0.398, 0.391, 0.389],
            "train_acc": [0.4834, 0.6104, 0.6323, 0.6454, 0.6532, 0.6565],
        },
        "TRANSFORMER": {
            "val_acc": [0.5664, 0.5858, 0.5947, 0.5981, 0.5992, 0.5992],
            "val_mae": [0.535, 0.509, 0.490, 0.488, 0.487, 0.488],
            "train_acc": [0.4773, 0.5721, 0.5888, 0.5981, 0.6034, 0.6063],
        },
    },
}

ABLATION_DATA = pd.DataFrame(
    [
        # PyTorch Built-In (3k/class, 3 epochs)
        {"Suite": "PyTorch Built-In", "SeqLen": 128, "Model": "GRU", "Acc (%)": 49.20, "MAE": 0.704, "Epoch (s)": 4.5, "Peak Mem (MB)": 236.6},
        {"Suite": "PyTorch Built-In", "SeqLen": 128, "Model": "TRANSFORMER", "Acc (%)": 47.75, "MAE": 0.729, "Epoch (s)": 5.9, "Peak Mem (MB)": 401.0},
        {"Suite": "PyTorch Built-In", "SeqLen": 256, "Model": "GRU", "Acc (%)": 52.66, "MAE": 0.612, "Epoch (s)": 6.6, "Peak Mem (MB)": 318.9},
        {"Suite": "PyTorch Built-In", "SeqLen": 256, "Model": "TRANSFORMER", "Acc (%)": 50.87, "MAE": 0.662, "Epoch (s)": 11.9, "Peak Mem (MB)": 720.6},
        {"Suite": "PyTorch Built-In", "SeqLen": 512, "Model": "GRU", "Acc (%)": 53.29, "MAE": 0.608, "Epoch (s)": 10.4, "Peak Mem (MB)": 395.5},
        {"Suite": "PyTorch Built-In", "SeqLen": 512, "Model": "TRANSFORMER", "Acc (%)": 51.32, "MAE": 0.648, "Epoch (s)": 26.9, "Peak Mem (MB)": 1381.9},
        # From-Scratch (3k/class, 3 epochs)
        {"Suite": "From-Scratch", "SeqLen": 128, "Model": "GRU", "Acc (%)": 35.84, "MAE": 1.034, "Epoch (s)": 16.7, "Peak Mem (MB)": 278.1},
        {"Suite": "From-Scratch", "SeqLen": 128, "Model": "TRANSFORMER", "Acc (%)": 38.46, "MAE": 1.012, "Epoch (s)": 2.3, "Peak Mem (MB)": 654.0},
        {"Suite": "From-Scratch", "SeqLen": 256, "Model": "GRU", "Acc (%)": 39.22, "MAE": 0.920, "Epoch (s)": 31.8, "Peak Mem (MB)": 494.4},
        {"Suite": "From-Scratch", "SeqLen": 256, "Model": "TRANSFORMER", "Acc (%)": 40.48, "MAE": 0.950, "Epoch (s)": 5.6, "Peak Mem (MB)": 1883.1},
        {"Suite": "From-Scratch", "SeqLen": 512, "Model": "GRU", "Acc (%)": 40.62, "MAE": 0.913, "Epoch (s)": 63.7, "Peak Mem (MB)": 927.0},
        {"Suite": "From-Scratch", "SeqLen": 512, "Model": "TRANSFORMER", "Acc (%)": 41.30, "MAE": 0.934, "Epoch (s)": 16.2, "Peak Mem (MB)": 6357.4},
    ]
)

MODEL_COLORS = {
    "RNN": "#4C72B0",
    "LSTM": "#55A868",
    "GRU": "#C44E52",
    "TRANSFORMER": "#8172B2",
}

# ---------------------------------------------------------------------------
# Main page square box navigation styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button {
        width: 100%;
        min-height: 62px;
        padding: 0.7rem 0.6rem;
        border-radius: 12px;
        border: 1.5px solid #D1D5DB;
        font-weight: 600;
        font-size: 0.94rem;
        text-align: center;
        box-shadow: 0 2px 5px rgba(0, 0, 0, 0.06);
        transition: all 0.15s ease-in-out;
    }
    div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button:hover {
        border-color: #C44E52;
        color: #C44E52;
        transform: translateY(-2px);
        box-shadow: 0 5px 12px rgba(196, 78, 82, 0.20);
    }
    div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button[kind="primary"] {
        background-color: #C44E52;
        border-color: #C44E52;
        color: #FFFFFF;
        box-shadow: 0 4px 12px rgba(196, 78, 82, 0.32);
    }
    div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] > button[kind="primary"]:hover {
        color: #FFFFFF;
        background-color: #B03E42;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

NAV_ITEMS = [
    ("overview", "📊 Overview"),
    ("curves", "📈 Training Curves"),
    ("compute", "⚡ Speed & Memory"),
    ("ablation", "📏 Seq-Length Ablation"),
    ("predict", "🔮 Live Predictor"),
]

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "overview"

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⭐ Yelp Seq Models")
    st.caption("5-Class Fine-Grained Sentiment Classification")
    st.markdown("**Dataset:** [Yelp Reviews 5-Class (Kaggle)](https://www.kaggle.com/datasets/yacharki/yelp-reviews-for-sa-finegrained-5-classes-csv)  \n650k train+val / 50k test")
    st.markdown("**Vocab:** 30,000 tokens (train-only)")
    st.markdown("**Config:** `d=128`, `layers=2`, `heads=4`, `dropout=0.3`, `max_seq_len=256`, `batch_size=256`")
    st.divider()
    st.markdown("**Research Report (PDF)**")
    st.markdown(
        "[View Report ↗](https://github.com/24f1002802/yelp-sequence-models-scratch-and-pytorch/blob/main/report/Yelp_Sequence_Models_Report.pdf)"
    )
    report_pdf_path = Path("report/Yelp_Sequence_Models_Report.pdf")
    if report_pdf_path.exists():
        st.download_button(
            label="Download Report (PDF)",
            data=report_pdf_path.read_bytes(),
            file_name="Yelp_Sequence_Models_Report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

st.markdown(
    """
    <div style="
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 1.25rem;
        margin-bottom: 1rem;
    ">
        <div style="flex: 1 1 auto; min-width: 0;">
            <h1 style="margin: 0 0 0.4rem 0; padding: 0; font-size: 2.05rem; line-height: 1.2; font-weight: 700; color: #111827;">
                Yelp 5-Class Sentiment: From-Scratch vs. PyTorch Built-In
            </h1>
            <p style="margin: 0; font-size: 0.98rem; color: #374151; line-height: 1.5;">
                Controlled comparison of <strong>Vanilla RNN</strong>, <strong>LSTM</strong>, <strong>GRU</strong>, and
                <strong>Transformer Encoder</strong> across exact accuracy, ordinal error (MAE, ±1 Star),
                parameter efficiency, training speed, and GPU memory.
            </p>
        </div>
        <div style="
            flex: 0 0 auto;
            border: 1px solid #E5E7EB;
            border-radius: 12px;
            padding: 0.8rem 1rem;
            background-color: #FFFFFF;
            box-shadow: 0 1px 4px rgba(0, 0, 0, 0.04);
            line-height: 1.45;
            white-space: nowrap;
        ">
            <div style="font-weight: 700; font-size: 0.96rem; color: #111827;">Shubham Yadav</div>
            <div style="font-size: 0.8rem; color: #6B7280; margin-bottom: 0.4rem;">IIT Madras · BS Data Science</div>
            <div style="font-size: 0.84rem; font-weight: 600;">
                <a href="https://github.com/24f1002802/yelp-sequence-models-scratch-and-pytorch" target="_blank"
                   style="color: #6366F1; text-decoration: none; margin-right: 0.8rem;">GitHub ↗</a>
                <a href="https://www.linkedin.com/in/shubham-yadav-402483345" target="_blank"
                   style="color: #0284C7; text-decoration: none;">LinkedIn ↗</a>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

nav_cols = st.columns(len(NAV_ITEMS), gap="small")
for col, (page_key, page_label) in zip(nav_cols, NAV_ITEMS):
    is_active = st.session_state["active_page"] == page_key
    with col:
        if st.button(
            page_label,
            key=f"nav_{page_key}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
        ):
            st.session_state["active_page"] = page_key
            st.rerun()

st.divider()
active_page = st.session_state["active_page"]

# ---------------------------------------------------------------------------
# Page 1: Overview
# ---------------------------------------------------------------------------
if active_page == "overview":
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Best Model", "GRU (PyTorch)", "+0.82 pp vs Scratch")
    k2.metric("Best Test Accuracy", "66.03%", "±1 Star: 96.82%")
    k3.metric("Lowest MAE", "0.383 stars", "RNN: 0.574 stars")
    k4.metric("Fused GRU Speedup", "17.0× faster", "80.0 s vs 1,356.1 s/ep")

    c1, c2 = st.columns(2)
    with c1:
        fig_acc = px.bar(
            TEST_RESULTS,
            x="Model",
            y="Acc (%)",
            color="Suite",
            barmode="group",
            text="Acc (%)",
            title="Test Accuracy (%) — 50k Reviews",
            color_discrete_sequence=["#4C72B0", "#DD8452"],
        )
        fig_acc.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_acc.update_layout(yaxis_range=[40, 75], legend_title_text="")
        st.plotly_chart(fig_acc, use_container_width=True)

    with c2:
        fig_mae = px.bar(
            TEST_RESULTS,
            x="Model",
            y="MAE",
            color="Suite",
            barmode="group",
            text="MAE",
            title="Mean Absolute Error (Stars, lower is better)",
            color_discrete_sequence=["#55A868", "#C44E52"],
        )
        fig_mae.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig_mae.update_layout(yaxis_range=[0, 0.72], legend_title_text="")
        st.plotly_chart(fig_mae, use_container_width=True)

    st.subheader("Full Benchmark Results Table")
    st.dataframe(TEST_RESULTS, use_container_width=True, hide_index=True)

    with st.expander("Key Research Findings & Limitations"):
        st.markdown(
            "- **Gating Matters:** GRU and LSTM beat Vanilla RNN by **+11.6–12.5 pp** in both notebooks thanks to additive state / update gates.\n"
            "- **GRU Wins Overall:** Best accuracy, Macro-F1, MAE, and ±1 Star Accuracy with **~25% fewer encoder-only parameters** than LSTM.\n"
            "- **Transformer Plateau:** Peaks around **60%** even after 10 epochs due to uniform masked mean pooling, `dropout=0.3`, and 2-layer depth.\n"
            "- **Limitations:** Default RNN/LSTM/GRU are unidirectional (`run_bidirectional_rnn=False`), and word-level tokenization leaves rare/non-English words as `<unk>`."
        )

# ---------------------------------------------------------------------------
# Tab 2: Training Curves
# ---------------------------------------------------------------------------
elif active_page == "curves":
    suite_choice = st.radio("Select Notebook Run", list(EPOCH_CURVES.keys()), horizontal=True)
    curves = EPOCH_CURVES[suite_choice]
    metric_choice = st.radio("Metric", ["Validation Accuracy", "Train Accuracy", "Validation MAE"], horizontal=True)
    key_map = {"Validation Accuracy": "val_acc", "Train Accuracy": "train_acc", "Validation MAE": "val_mae"}
    y_key = key_map[metric_choice]

    fig_curve = go.Figure()
    for model_name, series in curves.items():
        y_vals = series[y_key]
        epochs = list(range(1, len(y_vals) + 1))
        fig_curve.add_trace(
            go.Scatter(
                x=epochs,
                y=y_vals,
                mode="lines+markers",
                name=model_name,
                line=dict(color=MODEL_COLORS[model_name], width=2.5),
            )
        )
    fig_curve.update_layout(
        title=f"{metric_choice} by Epoch — {suite_choice}",
        xaxis_title="Epoch",
        yaxis_title=metric_choice,
        hovermode="x unified",
    )
    st.plotly_chart(fig_curve, use_container_width=True)

# ---------------------------------------------------------------------------
# Tab 3: Speed & Memory
# ---------------------------------------------------------------------------
elif active_page == "compute":
    c1, c2 = st.columns(2)
    with c1:
        fig_time = px.bar(
            TEST_RESULTS,
            x="Model",
            y="Epoch (s)",
            color="Suite",
            barmode="group",
            text="Epoch (s)",
            title="Average Training Time per Epoch (seconds, lower is better)",
            color_discrete_sequence=["#4C72B0", "#DD8452"],
        )
        fig_time.update_traces(texttemplate="%{text:.1f}s", textposition="outside")
        fig_time.update_layout(legend_title_text="")
        st.plotly_chart(fig_time, use_container_width=True)

    with c2:
        fig_mem = px.bar(
            TEST_RESULTS,
            x="Model",
            y="Peak Mem (MB)",
            color="Suite",
            barmode="group",
            text="Peak Mem (MB)",
            title="Peak GPU Memory (MB, lower is better)",
            color_discrete_sequence=["#55A868", "#8172B2"],
        )
        fig_mem.update_traces(texttemplate="%{text:.0f} MB", textposition="outside")
        fig_mem.update_layout(legend_title_text="")
        st.plotly_chart(fig_mem, use_container_width=True)

    st.subheader("Speedup Summary: From-Scratch Python Loops → PyTorch Fused Kernels")
    pt = TEST_RESULTS[TEST_RESULTS["Suite"] == "PyTorch Built-In (10 ep)"].set_index("Model")
    sc = TEST_RESULTS[TEST_RESULTS["Suite"] == "From-Scratch (6 ep)"].set_index("Model")
    speedup_df = pd.DataFrame(
        {
            "Model": pt.index,
            "Scratch (s/ep)": sc["Epoch (s)"].values,
            "PyTorch (s/ep)": pt["Epoch (s)"].values,
            "Speedup": (sc["Epoch (s)"] / pt["Epoch (s)"]).round(2).astype(str).values + "×",
            "Mem Reduction": (sc["Peak Mem (MB)"] / pt["Peak Mem (MB)"]).round(2).astype(str).values + "×",
            "Encoder Params": pt["Encoder Params"].values,
            "Total Params": pt["Total Params"].values,
        }
    )
    st.dataframe(speedup_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Tab 4: Seq-Length Ablation
# ---------------------------------------------------------------------------
elif active_page == "ablation":
    ab_suite = st.radio("Ablation Suite (3k/class, 3 epochs)", ["PyTorch Built-In", "From-Scratch"], horizontal=True)
    ab_df = ABLATION_DATA[ABLATION_DATA["Suite"] == ab_suite]

    c1, c2 = st.columns(2)
    with c1:
        fig_ab_acc = px.line(
            ab_df, x="SeqLen", y="Acc (%)", color="Model", markers=True,
            title=f"Accuracy vs Sequence Length ({ab_suite})",
            color_discrete_map=MODEL_COLORS,
        )
        fig_ab_acc.update_xaxes(tickvals=[128, 256, 512])
        st.plotly_chart(fig_ab_acc, use_container_width=True)

    with c2:
        fig_ab_mem = px.line(
            ab_df, x="SeqLen", y="Peak Mem (MB)", color="Model", markers=True,
            title=f"Peak GPU Memory vs Sequence Length ({ab_suite})",
            color_discrete_map=MODEL_COLORS,
        )
        fig_ab_mem.update_xaxes(tickvals=[128, 256, 512])
        st.plotly_chart(fig_ab_mem, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig_ab_mae = px.line(
            ab_df, x="SeqLen", y="MAE", color="Model", markers=True,
            title=f"MAE vs Sequence Length ({ab_suite})",
            color_discrete_map=MODEL_COLORS,
        )
        fig_ab_mae.update_xaxes(tickvals=[128, 256, 512])
        st.plotly_chart(fig_ab_mae, use_container_width=True)

    with c4:
        fig_ab_time = px.line(
            ab_df, x="SeqLen", y="Epoch (s)", color="Model", markers=True,
            title=f"Epoch Time (s) vs Sequence Length ({ab_suite})",
            color_discrete_map=MODEL_COLORS,
        )
        fig_ab_time.update_xaxes(tickvals=[128, 256, 512])
        st.plotly_chart(fig_ab_time, use_container_width=True)

    st.dataframe(ab_df.drop(columns=["Suite"]), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Tab 5: Live Predictor (auto-enables when outputs/ weights exist)
# ---------------------------------------------------------------------------
elif active_page == "predict":
    outputs_dir = Path("outputs")
    model_keys = ("rnn", "lstm", "gru", "transformer")

    def find_suites() -> dict[str, tuple[Path, list[str]]]:
        suites: dict[str, tuple[Path, list[str]]] = {}
        for label, folder in [
            ("PyTorch Built-In", outputs_dir / "pytorch"),
            ("From-Scratch", outputs_dir / "scratch"),
        ]:
            vpath = folder / "vocab.json"
            found = [m for m in model_keys if (folder / f"best_{m}.pt").exists()]
            if vpath.exists() and found:
                suites[label] = (folder, found)
        if not suites:
            vpath = outputs_dir / "vocab.json"
            found = [m for m in model_keys if (outputs_dir / f"best_{m}.pt").exists()]
            if vpath.exists() and found:
                suites["Default (`outputs/`)"] = (outputs_dir, found)
        return suites

    suites = find_suites()

    if suites:
        try:
            import torch
            import torch.nn.functional as F
            from models import encode_text, load_checkpoint_auto

            @st.cache_resource
            def load_suite_bundle(folder_str: str, model_names: tuple[str, ...]):
                folder = Path(folder_str)
                with open(folder / "vocab.json", "r", encoding="utf-8") as f:
                    itos = json.load(f)
                stoi = {tok: idx for idx, tok in enumerate(itos)}
                loaded = {}
                for m_name in model_names:
                    model, variant = load_checkpoint_auto(
                        m_name, str(folder / f"best_{m_name}.pt"), len(itos)
                    )
                    loaded[m_name] = (model, variant)
                return stoi, loaded

            selected_suite = (
                st.radio("Model Suite", list(suites.keys()), horizontal=True)
                if len(suites) > 1
                else next(iter(suites.keys()))
            )
            suite_folder, available_models = suites[selected_suite]
            stoi, loaded_models = load_suite_bundle(str(suite_folder), tuple(available_models))

            example_reviews = {
                "5★ — Very Positive": "The food was delicious and the service was super friendly, definitely coming back!",
                "4★ — Positive": "Really nice atmosphere and tasty pasta. Wait time was a little long on a Friday night, but overall we had a great dinner.",
                "3★ — Neutral / Average": "It was okay. Nothing stood out as amazing, and nothing was terrible either. Decent spot if you are nearby.",
                "2★ — Negative": "The burger was dry and the fries arrived cold. Our server checked in once and forgot the drinks we asked for.",
                "1★ — Very Negative": "Worst restaurant experience ever. Rude staff, dirty tables, waited over an hour for raw food, and they still refused to fix the order.",
                "Mixed Sentiment (Pos → Neg)": "We used to love coming here every weekend for brunch, and the decor is still lovely. Unfortunately, the quality has gone downhill completely and our last two visits were awful.",
                "Neutral / Factual (No Sentiment)": "We arrived at 7 pm on Tuesday and parked in the lot behind the building. The menu has appetizers, entrees, and desserts.",
            }

            selected_example = st.selectbox(
                "Quick sample reviews (pick one to auto-fill, or edit below):",
                list(example_reviews.keys()),
                index=0,
            )

            if st.session_state.get("last_example") != selected_example:
                st.session_state["review_input"] = example_reviews[selected_example]
                st.session_state["last_example"] = selected_example

            sample_review = st.text_area(
                "Enter a review to predict its star rating (1★–5★):",
                key="review_input",
                height=120,
            )

            if st.button("Predict Rating", type="primary"):
                if not sample_review.strip():
                    st.warning("Please enter a review first.")
                else:
                    ids, lens = encode_text(sample_review, stoi, max_len=256)
                    pred_results = []
                    summary_rows = []
                    for m_name, (model, variant) in loaded_models.items():
                        with torch.no_grad():
                            probs = F.softmax(model(ids, lens), dim=-1)[0].tolist()
                        pred_star = int(max(range(5), key=lambda i: probs[i])) + 1
                        expected_star = sum((i + 1) * p for i, p in enumerate(probs))
                        pred_results.append((m_name, variant, pred_star, probs))
                        summary_rows.append(
                            {
                                "Model": m_name.upper(),
                                "Variant": variant,
                                "Predicted": f"{pred_star} ★",
                                "Expected": f"{expected_star:.2f} ★",
                                "Confidence": f"{probs[pred_star - 1] * 100:.1f}%",
                                "1★": f"{probs[0] * 100:.1f}%",
                                "2★": f"{probs[1] * 100:.1f}%",
                                "3★": f"{probs[2] * 100:.1f}%",
                                "4★": f"{probs[3] * 100:.1f}%",
                                "5★": f"{probs[4] * 100:.1f}%",
                            }
                        )

                    st.subheader("Quick Prediction Summary")
                    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

                    cols = st.columns(len(pred_results))
                    for col, (m_name, variant, pred_star, probs) in zip(cols, pred_results):
                        with col:
                            st.markdown(f"### {m_name.upper()}")
                            st.caption(variant)
                            st.metric("Predicted Rating", f"{pred_star} ★", f"{probs[pred_star - 1] * 100:.1f}% conf")
                            prob_df = pd.DataFrame({"Stars": ["1★", "2★", "3★", "4★", "5★"], "Probability": probs})
                            st.bar_chart(prob_df.set_index("Stars"))
        except Exception as exc:
            st.error(f"Could not load model checkpoints for live inference: {exc}")
    else:
        st.info(
            "Live inference will **auto-enable** once you add trained checkpoints from **PyTorch**, **From-Scratch**, or **both**."
        )
        st.markdown(
            "### Recommended folder layout for both notebooks\n"
            "```text\n"
            "outputs/\n"
            "├── pytorch/\n"
            "│   ├── vocab.json\n"
            "│   ├── best_rnn.pt          (optional)\n"
            "│   ├── best_lstm.pt         (optional)\n"
            "│   ├── best_gru.pt          (recommended — 66.03%)\n"
            "│   └── best_transformer.pt  (optional)\n"
            "└── scratch/\n"
            "    ├── vocab.json\n"
            "    ├── best_rnn.pt          (optional)\n"
            "    ├── best_lstm.pt         (optional)\n"
            "    ├── best_gru.pt          (recommended — 65.21%)\n"
            "    └── best_transformer.pt  (optional)\n"
            "```\n"
            "*(You can also put a single notebook's files directly inside `outputs/` and it will auto-detect them.)*"
        )
