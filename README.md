# Decision Tree Trading Model

A small, end-to-end Machine Learning project that trains a **Decision Tree classifier**
to turn daily price & volume into a readable **买入 / 持有 / 卖出** (buy / hold / sell)
view for **SPY**, then backtests a fixed **72-share** long/flat rule.

## Strategy rule

| Next day's close vs today | Label |
|---|---|
| Up more than **1%** | **买入** (buy) |
| Down more than **1%** | **卖出** (sell) |
| Anything in between | **持有** (hold) |

- Features: **daily price and volume only** (returns, SMA ratios, volatility, volume z-scores, ranges).
- The fitted tree is exported as human-readable splits in `outputs/tree_rules.txt`.
- Backtest: on a buy signal hold **72 shares**; on sell/hold stay flat (no short).

## What you will learn

| ML idea | How it shows up here |
|---|---|
| **Supervised learning** | Past price/volume features → next-day class (`买入` / `持有` / `卖出`) |
| **Feature engineering** | Returns, SMA ratios, volatility, volume z-scores from daily OHLCV |
| **Decision Tree** | Recursive binary splits that maximize class purity (Gini) |
| **Regularization** | `max_depth`, `min_samples_leaf` to limit overfitting |
| **Time-series validation** | Chronological train/test + `TimeSeriesSplit` (no shuffle) |
| **Class imbalance** | `class_weight="balanced"` |
| **Evaluation vs utility** | Accuracy / macro-F1 **and** a 72-share long/flat equity backtest |

## Quick start

```bash
pip install -r requirements.txt

# Alpaca key/secret required for historical bars (Market Data API)
export ALPACA_API_KEY='PK...'
export ALPACA_API_SECRET='...'
# optional: export ALPACA_DATA_URL='https://data.alpaca.markets/v2'

python train.py
```

Artifacts land in `outputs/`:

- `summary.json` — metrics, importances, equity samples
- `training_report.png` — importance + equity chart
- `decision_tree_model.joblib` — fitted sklearn model
- `tree_rules.txt` — human-readable split rules
- `SPY_ohlcv.csv` — cached market data

View the backtest UI:

```bash
cd web
python -m http.server 8000
```

Open http://127.0.0.1:8000

## Alpaca paper trading (verify the idea live)

Use a **paper** API key + secret. Do **not** commit keys; put them in the environment only.

```bash
pip install -r requirements.txt

# Linux/macOS:
export ALPACA_API_KEY='PK...'
export ALPACA_API_SECRET='...'
export ALPACA_BASE_URL='https://paper-api.alpaca.markets/v2'

# Windows PowerShell:
# $env:ALPACA_API_KEY="PK..."
# $env:ALPACA_API_SECRET="..."
# $env:ALPACA_BASE_URL="https://paper-api.alpaca.markets/v2"

python paper_trade.py --dry-run   # signal only (default size: 72 shares)
python paper_trade.py             # place paper order for 72 shares if 买入
python paper_dashboard.py         # local account web UI → http://127.0.0.1:8765/
```

## Pipeline

1. **Data** — daily SPY bars via **Alpaca Market Data** (same key/secret; history depth depends on your data subscription)
2. **Labels** — next-day return: `> +1%` → 买入, `< -1%` → 卖出, else 持有
3. **Features** — price/volume only (no external fundamentals)
4. **Model** — `sklearn.tree.DecisionTreeClassifier`
5. **Backtest** — test window only; buy → hold 72 shares next day, else flat

## Why a Decision Tree for trading?

- **Interpretable**: you can read the splits (`tree_rules.txt`)
- **Nonlinear**: captures threshold rules on returns / volume
- **No scaling needed**: trees split on raw feature values
- **Honest limitation**: single trees overfit noise; real systems often use forests / boosting, transaction costs, and walk-forward retraining

## Project layout

```
train.py              # train + backtest entrypoint
paper_trade.py        # Alpaca paper verification (72 shares by default)
paper_dashboard.py    # local web view of the paper account
.env.example          # template for Alpaca env vars (no real secrets)
src/data.py           # Alpaca Market Data download + cache OHLCV
src/features.py       # price/volume features + 买入/持有/卖出 labels
src/model.py          # train / CV / metrics
src/backtest.py       # fixed-share long/flat equity simulation
web/                  # static backtest UI
outputs/              # generated artifacts
```

## Disclaimer

This is an **educational** demo, not financial advice. Past patterns do not guarantee future returns; always account for costs, slippage, and regime change.
