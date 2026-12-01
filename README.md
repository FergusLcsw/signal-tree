# Decision Tree Trading Model

A small, end-to-end Machine Learning project that trains a **Decision Tree classifier** to predict short-horizon market direction on **SPY**, then runs a simple long/flat backtest on a held-out time window.

## What you will learn

| ML idea | How it shows up here |
|---|---|
| **Supervised learning** | Past technical features → future return class (`buy` / `hold` / `sell`) |
| **Feature engineering** | RSI, SMA ratios, MACD, volatility, volume z-score from OHLCV |
| **Decision Tree** | Recursive binary splits that maximize class purity (Gini) |
| **Regularization** | `max_depth`, `min_samples_leaf` to limit overfitting |
| **Time-series validation** | Chronological train/test + `TimeSeriesSplit` (no shuffle) |
| **Class imbalance** | `class_weight="balanced"` |
| **Evaluation vs utility** | Accuracy / macro-F1 **and** a long/flat equity backtest |

## Quick start

```bash
pip install -r requirements.txt
python train.py
```

Artifacts land in `outputs/`:

- `summary.json` — metrics, importances, equity samples
- `training_report.png` — importance + equity chart
- `decision_tree_model.joblib` — fitted sklearn model
- `tree_rules.txt` — human-readable split rules
- `SPY_ohlcv.csv` — cached market data

## Alpaca paper trading (verify the idea live)

Use a **paper** API key + secret from someone who shared an Alpaca paper account.
Do **not** commit keys; put them in the environment only.

```bash
# 1) Install deps
pip install -r requirements.txt

# 2) Set the paper credentials you were given
export ALPACA_API_KEY='PK...'          # key from the other person
export ALPACA_API_SECRET='...'          # secret from the other person
export ALPACA_BASE_URL='https://paper-api.alpaca.markets/v2'

# 3) Optional: confirm the account works
curl -s \
  -H "APCA-API-KEY-ID: $ALPACA_API_KEY" \
  -H "APCA-API-SECRET-KEY: $ALPACA_API_SECRET" \
  https://paper-api.alpaca.markets/v2/account

# 4) Dry-run (signal only, no order)
python paper_trade.py --dry-run

# 5) Submit a paper order matching the model (buy→long SPY, else flat)
python paper_trade.py
```

How auth works: every Alpaca request sends headers `APCA-API-KEY-ID` and
`APCA-API-SECRET-KEY` against the paper base URL. `paper_trade.py` reads those
from the env vars above, loads `outputs/decision_tree_model.joblib`, computes
the latest SPY signal, and syncs the paper position (market order when open,
market-on-open `opg` when closed). Report: `outputs/paper_verification.json`.

### Paper account web dashboard

API key/secret do **not** log you into [Alpaca’s website](https://app.alpaca.markets).
They only unlock the API. This repo includes a **local** dashboard that uses those
env vars server-side and shows equity, positions, and orders in the browser:

```bash
# same env vars as above, then:
python paper_dashboard.py
```

Open http://127.0.0.1:8765/  
(Windows CMD: use `set ALPACA_API_KEY=...` instead of `export`.)

## Pipeline

1. **Data** — daily SPY bars via Yahoo Finance (`2015 → present`)
2. **Labels** — 5-day forward return: `> +0.5%` → buy, `< -0.5%` → sell, else hold
3. **Features** — 14 technical indicators (no price levels; relative / normalized)
4. **Model** — `sklearn.tree.DecisionTreeClassifier`
5. **Backtest** — on the test window only; buy signal → long next day, otherwise flat

## Why a Decision Tree for trading?

- **Interpretable**: you can read the splits (`tree_rules.txt`)
- **Nonlinear**: captures threshold rules like “RSI low AND SMA below price”
- **No scaling needed**: trees split on raw feature values
- **Honest limitation**: single trees overfit noise; real systems often use forests / boosting, transaction costs, and walk-forward retraining

## Project layout

```
train.py              # end-to-end training entrypoint
paper_trade.py        # Alpaca paper verification (key/secret via env)
.env.example          # template for Alpaca env vars (no real secrets)
src/data.py           # download + cache OHLCV
src/features.py       # indicators + labels
src/model.py          # train / CV / metrics
src/backtest.py       # long/flat equity simulation
outputs/              # generated artifacts
```

## Disclaimer

This is an **educational** demo, not financial advice. Past patterns do not guarantee future returns; always account for costs, slippage, and regime change.
