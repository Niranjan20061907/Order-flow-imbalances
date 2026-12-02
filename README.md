<div align="center">

<img src=".github/banner.svg" width="100%" alt="Order Flow Imbalance: OFI features and baseline models on simulated order-book data" />

<img src="https://img.shields.io/badge/python-3.x-0D1219?style=flat-square&logo=python&logoColor=00FF9C&labelColor=080B10" alt="Python" />
<img src="https://img.shields.io/badge/pandas-features-0D1219?style=flat-square&logo=pandas&logoColor=9D7CFF&labelColor=080B10" alt="pandas" />
<img src="https://img.shields.io/badge/scikit--learn-baselines-0D1219?style=flat-square&logo=scikitlearn&logoColor=00D9FF&labelColor=080B10" alt="scikit-learn" />
<img src="https://img.shields.io/badge/data-synthetic-0D1219?style=flat-square&labelColor=080B10" alt="Synthetic data" />

[Concept](#what-is-order-flow-imbalance) · [Pipeline](#pipeline) · [Results](#baseline-results) · [Run it](#run-it) · [Roadmap](#roadmap)

</div>

## Overview

A market-microstructure research project. It asks whether **order flow imbalance (OFI)**, the net aggressive buying vs. selling pressure, can predict **short-term mid-price moves**. This first stage builds the full pipeline end to end on **simulated** limit-order-book and trade data: data generation, resampling, OFI features, return and direction labels, and baseline models with a chronological train/test split.

## What is order flow imbalance?

Over a short window Δt, OFI sums signed volume:

$$\text{OFI}(t, \Delta t) = \sum_k \text{signed volume}_k$$

Aggressive buys lifting the ask push the price up, and aggressive sells hitting the bid push it down. Richer definitions also count quote additions and cancellations at the best bid and ask. This project starts with the trade-based approximation, `buy_volume − sell_volume` per time bucket.

## Pipeline

```mermaid
flowchart LR
    G["generate_synthetic_lob_trades<br/>random-walk mid · fixed spread<br/>random sizes and trade sides"] --> R["make_resampled_dataframe<br/>align LOB + trades per bucket"]
    R --> F["add_ofi_features<br/>ofi · ofi_sum_5 · ofi_sum_20 · ofi_norm"]
    F --> L["add_return_and_labels<br/>H = 10 steps · ±1e-4 threshold<br/>direction ∈ {−1, 0, +1}"]
    L --> M["Baselines (80/20 chronological split)<br/>LinearRegression → future return<br/>LogisticRegression → direction"]

    classDef s fill:#160F2A,stroke:#9D7CFF,color:#E6EDF3
    class G,R,F,L,M s
```

| Module | Contents |
|---|---|
| `src/data_utils.py` | Synthetic LOB and trade generator (seeded) and per-bucket resampling of buy/sell volume |
| `src/ofi_features.py` | OFI, rolling OFI sums (5 and 20 steps), volume-normalised OFI, future returns and 3-class direction labels |
| `notebooks/01_data_preparation.ipynb` | Generate and inspect data |
| `notebooks/02_ofi_features_and_labels.ipynb` | Build features and labels, write `data/processed/ofi_features_labels.csv` |
| `notebooks/03_models_baseline_vs_nn.ipynb` | Train and evaluate the baselines |

## Baseline results

From the committed notebook outputs: 1,000 simulated one-second steps and a time-ordered 80/20 split (792 train, 198 test).

| Model | Target | Test result |
|---|---|---|
| Linear regression | 10-step future return | MSE 1.46 × 10⁻⁷ |
| Logistic regression | direction (down / flat / up) | accuracy 0.556 (majority class: 0.465) |

**How to read this:** in the simulator the mid-price is a random walk and trade sides are drawn independently of it, so OFI carries no real predictive signal here. The model never predicts the *flat* class, and its accuracy edge is not meaningful on 198 test samples. These numbers validate the *pipeline*, not a trading signal. The next step is to test it on real order-book data.

## Run it

```bash
git clone https://github.com/Niranjan20061907/Order-flow-imbalances.git
cd Order-flow-imbalances
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/        # run 01 → 02 → 03 in order
```

`data/` is git-ignored. Notebook 02 writes the processed CSV that notebook 03 reads.

## Roadmap

- [x] Synthetic LOB and trade generator, resampling, OFI features, labels
- [x] Linear and logistic regression baselines with a chronological split
- [ ] Real order-book / trade data (e.g. crypto exchange L2 snapshots)
- [ ] Quote-based OFI (Cont, Kukanov & Stoikov style) using best-level size changes
- [ ] Neural-network model (MLP) and walk-forward evaluation
- [ ] Simple backtest with transaction costs

---

<div align="center"><sub><code>03 // SOFTWARE &amp; RESEARCH</code> · part of <a href="https://github.com/Niranjan20061907">Niranjan K's portfolio</a></sub></div>
