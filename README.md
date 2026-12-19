# Yelp 5-Class Sentiment Analysis: Sequence Models (From-Scratch vs. PyTorch Built-In)

## Author

- **Name:** Shubham Yadav
- **Education:** IIT Madras — BS in Data Science and Applications
- **LinkedIn:** [linkedin.com/in/shubham-yadav-402483345](https://www.linkedin.com/in/shubham-yadav-402483345)
- **Live Demo:** [Yelp Sequence Models: Scratch vs PyTorch · Streamlit](https://yelp-sequence-models-scratch-and-pytorch.streamlit.app/)
- **Report (PDF):** [Yelp_Sequence_Models_Report.pdf](report/Yelp_Sequence_Models_Report.pdf)

---

A controlled, reproducible benchmark comparing four foundational sequence architectures on **5-class fine-grained Yelp review sentiment classification** (`1★` to `5★`), implemented both **from scratch** (`nn.Linear` + tensor ops) and with **PyTorch built-in fused layers** (`pack_padded_sequence` + `nn.TransformerEncoder`), paired with an interactive **Streamlit** dashboard and live review rating predictor.

- **Dataset:** [Yelp Reviews for SA Fine-Grained 5 Classes CSV (Kaggle)](https://www.kaggle.com/datasets/yacharki/yelp-reviews-for-sa-finegrained-5-classes-csv)
- **Models Compared:** Vanilla Elman **RNN**, **LSTM**, **GRU**, and Pre-LN **Transformer Encoder**
- **Interactive App:** [yelp-sequence-models-scratch-and-pytorch.streamlit.app](https://yelp-sequence-models-scratch-and-pytorch.streamlit.app/) (`app.py` — Benchmark Dashboard + Live `1★–5★` Predictor)
- **Full Report (PDF):** [Yelp_Sequence_Models_Report.pdf](report/Yelp_Sequence_Models_Report.pdf)

---

## Project Overview

This repository contains two parallel, leakage-free studies trained on the **full Yelp 5-Class dataset** (`650,000` train+val reviews, `50,000` test reviews):

1. **From-Scratch Suite** (`NOTEBOOKS/dl-seq-model-comparison_scratch.ipynb`, **6 epochs**)
   - Every gate, recurrence step, positional encoding, and multi-head self-attention block is built manually using `nn.Linear` and raw tensor operations (no `nn.RNN`, `nn.LSTM`, `nn.GRU`, or `nn.TransformerEncoder`).
   - Padding-safe hidden state updates using `torch.where(t < lengths, h_next, h_prev)`.
   - Forget-gate bias initialized to `1.0` in LSTM to support early gradient flow.
2. **PyTorch Built-In Suite** (`NOTEBOOKS/dl-seq-model-comparison.ipynb`, **10 epochs**)
   - Uses optimized cuDNN/fused `nn.RNN`, `nn.LSTM`, `nn.GRU` with `pack_padded_sequence`, and `nn.TransformerEncoder` (Pre-LN, GELU FFN, masked mean pooling).

### Experimental Controls
- **Unbiased per-class sampling** (random sampling per star class instead of CSV order).
- **Stratified 90/10 split:** `585,000` train (`117,000`/class), `65,000` val (`13,000`/class), `50,000` test (`10,000`/class).
- **Train-only vocabulary:** `30,000` tokens (`min_freq=2`), preventing validation/test leakage.
- **Shared configuration:** `embed_dim=128`, `hidden_size/d_model=128`, `num_layers=2`, `num_heads=4`, `d_ff=256`, `dropout=0.3`, `max_seq_len=256`, `batch_size=256`, `AdamW(lr=1e-3, weight_decay=1e-4)`, cosine schedule with `10%` warmup, gradient clipping (`1.0`), AMP enabled.
- **Beyond accuracy:** Evaluates **Macro-F1**, **MAE** (average star error), **±1 Star Accuracy**, **Encoder-only vs. Total Parameters**, **Peak GPU Memory (MB)**, and **Sequence-Length Ablations (`128 / 256 / 512`)**.

---

## Repository Structure

```text
yelp-sequence-models-scratch-and-pytorch/
├── NOTEBOOKS/
│   ├── dl-seq-model-comparison.ipynb          # PyTorch Built-In (10 epochs) + findings
│   └── dl-seq-model-comparison_scratch.ipynb  # From-Scratch (6 epochs) + findings
├── outputs/
│   ├── pytorch/                               # Full-run PyTorch checkpoints + vocab.json
│   │   ├── vocab.json
│   │   ├── best_rnn.pt
│   │   ├── best_lstm.pt
│   │   ├── best_gru.pt
│   │   └── best_transformer.pt
│   └── scratch/                               # From-Scratch checkpoints + vocab.json
│       ├── vocab.json
│       ├── best_rnn.pt
│       ├── best_lstm.pt
│       ├── best_gru.pt
│       └── best_transformer.pt
├── report/
│   └── Yelp_Sequence_Models_Report.pdf        # Full 6-page benchmark PDF report
├── .streamlit/
│   └── config.toml                            # Theme & headless server config
├── app.py                                     # Streamlit dashboard + Live Predictor
├── models.py                                  # Fast* & Scratch* model definitions + auto-loader
├── requirements.txt                           # Deployment dependencies (CPU PyTorch wheel)
├── .gitignore
└── README.md
```

---

## Benchmark Results (50,000 Test Reviews)

### PyTorch Built-In (`dl-seq-model-comparison.ipynb`, 10 Epochs)

| Model | Context | Total Params | Encoder-Only | Test Acc | Macro-F1 | MAE | ±1 Star | Epoch (s) | Peak Mem (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **RNN** | Unidirectional | 3,906,693 | 66,693 | 54.31% | 0.5374 | 0.574 | 91.54% | 79.6 | 205.1 |
| **LSTM** | Unidirectional | 4,104,837 | 264,837 | 65.91% | 0.6581 | 0.384 | 96.81% | 82.5 | 316.3 |
| **GRU** | Unidirectional | 4,038,789 | 198,789 | **66.03%** | **0.6587** | **0.383** | **96.82%** | **80.0** | 322.2 |
| **Transformer** | Bidirectional (Self-Attn) | 4,105,861 | 265,861 | 60.01% | 0.5926 | 0.484 | 93.91% | 150.4 | 720.6 |

### From-Scratch (`dl-seq-model-comparison_scratch.ipynb`, 6 Epochs)

| Model | Context | Total Params | Encoder-Only | Test Acc | Macro-F1 | MAE | ±1 Star | Epoch (s) | Peak Mem (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **RNN** | Unidirectional | 3,906,437 | 66,437 | 52.67% | 0.5157 | 0.601 | 90.76% | 780.4 | 238.4 |
| **LSTM** | Unidirectional | 4,103,813 | 263,813 | 65.08% | 0.6494 | 0.398 | 96.45% | 1,343.4 | 463.9 |
| **GRU** | Unidirectional | 4,038,789 | 198,789 | **65.21%** | **0.6504** | **0.395** | **96.57%** | 1,356.1 | 494.4 |
| **Transformer** | Bidirectional (Self-Attn) | 4,105,861 | 265,861 | 59.69% | 0.5891 | 0.489 | 93.81% | **240.6** | 1,883.1 |

### Speedup: From-Scratch Python Loops → PyTorch Fused Kernels

| Model | Scratch (s/ep) | PyTorch (s/ep) | Speedup | Mem Reduction |
|---|---:|---:|---:|---:|
| **RNN** | 780.4 | 79.6 | **9.8×** | 1.16× |
| **LSTM** | 1,343.4 | 82.5 | **16.3×** | 1.47× |
| **GRU** | 1,356.1 | 80.0 | **17.0×** | 1.53× |
| **Transformer** | 240.6 | 150.4 | **1.6×** | 2.61× |

### Sequence-Length Ablation (`128` vs. `256` vs. `512`, 3k/class, 3 epochs)

| Suite | SeqLen | Model | Test Acc | MAE | Epoch (s) | Peak Mem (MB) |
|---|---:|---|---:|---:|---:|---:|
| PyTorch | 128 | GRU | 49.20% | 0.704 | 4.5 | 236.6 |
| PyTorch | 128 | Transformer | 47.75% | 0.729 | 5.9 | 401.0 |
| PyTorch | 256 | GRU | 52.66% | 0.612 | 6.6 | 318.9 |
| PyTorch | 256 | Transformer | 50.87% | 0.662 | 11.9 | 720.6 |
| PyTorch | 512 | GRU | **53.29%** | **0.608** | 10.4 | 395.5 |
| PyTorch | 512 | Transformer | 51.32% | 0.648 | 26.9 | 1,381.9 |
| Scratch | 128 | GRU | 35.84% | 1.034 | 16.7 | 278.1 |
| Scratch | 128 | Transformer | 38.46% | 1.012 | 2.3 | 654.0 |
| Scratch | 256 | GRU | 39.22% | 0.920 | 31.8 | 494.4 |
| Scratch | 256 | Transformer | 40.48% | 0.950 | 5.6 | 1,883.1 |
| Scratch | 512 | GRU | 40.62% | 0.913 | 63.7 | 927.0 |
| Scratch | 512 | Transformer | 41.30% | 0.934 | 16.2 | 6,357.4 |

---

## Key Findings & Limitations

- **Gating wins on long reviews:** LSTM and GRU beat Vanilla RNN by **+11.6–12.5 pp** in both notebooks. **GRU** achieves the best overall quality (`66.03%` Acc, `0.383` MAE, `96.82%` ±1 Star) with **~25% fewer encoder-only parameters** than LSTM.
- **High ordinal agreement:** Most errors are between adjacent ratings (`1★↔2★`, `4★↔5★`), giving **>96.5% ±1 Star Accuracy** for GRU and LSTM.
- **Fused kernels flip speed:** In the from-scratch run, Transformer is `5.6×` faster than GRU because RNN cells loop sequentially in Python. With PyTorch fused kernels + `pack_padded_sequence`, **GRU is `1.9×` faster than `nn.TransformerEncoder`** and uses **`2.2×` less GPU memory**.
- **Transformer plateau:** Even at 10 epochs, the 2-layer Transformer plateaus around **60%** (`59.69% → 60.01%`), driven by uniform masked mean pooling, `dropout=0.3`, and shallow depth.
- **Export note on Scratch checkpoints:** In the original scratch notebook run, the sequence-length ablation cell saved to the same `outputs/best_gru.pt` and `outputs/best_transformer.pt` filenames, overwriting those two full-run checkpoints with the smaller 3-epoch ablation weights. All four **PyTorch Built-In** checkpoints in `outputs/pytorch/` are full-run weights.

---

## Streamlit Web App Features

The interactive dashboard (`app.py`) includes 5 square-box navigation views:
1. **📊 Overview** — Headline KPIs, Accuracy & MAE comparisons, full 50k test results table, and summary findings.
2. **📈 Training Curves** — Interactive epoch-by-epoch Validation Accuracy, Train Accuracy, and Validation MAE plots for both suites.
3. **⚡ Speed & Memory** — Epoch time, peak GPU memory, and Scratch-to-PyTorch speedup breakdown.
4. **📏 Seq-Length Ablation** — Interactive `128 / 256 / 512` scaling charts for both GRU and Transformer.
5. **🔮 Live Predictor** — Suite switcher (`PyTorch Built-In` / `From-Scratch`), 7 ready-to-test sample reviews (1★–5★, mixed sentiment, neutral), a **Quick Prediction Summary** table (`Model | Variant | Predicted | Expected | Confidence | 1★–5★`), and per-model probability bar charts.

---

## How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/24f1002802/yelp-sequence-models-scratch-and-pytorch.git
   cd yelp-sequence-models-scratch-and-pytorch
   ```

2. **(Optional) Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies** (uses lightweight CPU-only PyTorch wheel):
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
   Open **http://localhost:8501** in your browser.

---

## How to Deploy on Streamlit Community Cloud (Free)

1. Make sure all app files and model outputs (`app.py`, `models.py`, `requirements.txt`, `.streamlit/config.toml`, and `outputs/pytorch/*` / `outputs/scratch/*`) are pushed to your GitHub repository on branch `main`.
2. Go to **[share.streamlit.io](https://share.streamlit.io/)** and sign in with GitHub.
3. Click **New app** and configure:
   - **Repository:** `24f1002802/yelp-sequence-models-scratch-and-pytorch`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Deploy**. Streamlit Cloud installs `requirements.txt` automatically (CPU PyTorch) and gives you a live public URL.
5. Every subsequent `git push` to `main` automatically redeploys the app. *(Free-tier apps sleep after inactivity and wake up in a few seconds when visited.)*
