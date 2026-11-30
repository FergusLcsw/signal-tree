window.MODEL_DATA = {
  "ticker": "SPY",
  "date_start": "2015-03-16",
  "date_end": "2026-11-27",
  "test_start": "2023-12-20",
  "test_end": "2026-11-27",
  "n_rows": 2945,
  "horizon_days": 5,
  "threshold": 0.005,
  "max_depth": 5,
  "min_samples_leaf": 40,
  "label_counts": {
    "buy": 1417,
    "sell": 831,
    "hold": 697
  },
  "train": {
    "accuracy": 0.4977,
    "macro_f1": 0.4929,
    "n_samples": 2208
  },
  "test": {
    "accuracy": 0.4043,
    "macro_f1": 0.3799,
    "n_samples": 737
  },
  "cv_macro_f1": [
    0.3496,
    0.3751,
    0.3825,
    0.3333,
    0.3635
  ],
  "cv_macro_f1_mean": 0.3608,
  "feature_importances": [
    {
      "feature": "volatility_10",
      "importance": 0.3685
    },
    {
      "feature": "macd",
      "importance": 0.1255
    },
    {
      "feature": "macd_signal",
      "importance": 0.0989
    },
    {
      "feature": "return_10d",
      "importance": 0.0894
    },
    {
      "feature": "volume_zscore_20",
      "importance": 0.0843
    },
    {
      "feature": "sma_ratio_50",
      "importance": 0.0745
    },
    {
      "feature": "sma_ratio_20",
      "importance": 0.0719
    },
    {
      "feature": "high_low_range",
      "importance": 0.0355
    },
    {
      "feature": "macd_hist",
      "importance": 0.0268
    },
    {
      "feature": "volatility_20",
      "importance": 0.0249
    }
  ],
  "confusion_matrix": {
    "labels": [
      "sell",
      "hold",
      "buy"
    ],
    "matrix": [
      [
        52,
        66,
        91
      ],
      [
        34,
        73,
        67
      ],
      [
        103,
        78,
        173
      ]
    ]
  },
  "backtest": {
    "total_return": 0.7058,
    "buy_hold_return": 0.6063,
    "sharpe": 1.6181,
    "buy_hold_sharpe": 1.0907,
    "max_drawdown": -0.0865,
    "buy_hold_max_drawdown": -0.1876,
    "time_in_market": 0.4478,
    "n_days": 737,
    "final_equity": 17058.2755,
    "buy_hold_final": 16062.7474
  },
  "equity_curve": [
    {
      "date": "2023-12-20",
      "value": 10000.0
    },
    {
      "date": "2024-01-09",
      "value": 10123.94
    },
    {
      "date": "2024-01-26",
      "value": 10179.7
    },
    {
      "date": "2024-02-13",
      "value": 10270.3
    },
    {
      "date": "2024-03-01",
      "value": 10590.34
    },
    {
      "date": "2024-03-19",
      "value": 10749.19
    },
    {
      "date": "2024-04-05",
      "value": 10861.48
    },
    {
      "date": "2024-04-23",
      "value": 10796.81
    },
    {
      "date": "2024-05-09",
      "value": 11106.84
    },
    {
      "date": "2024-05-28",
      "value": 11173.68
    },
    {
      "date": "2024-06-13",
      "value": 11328.35
    },
    {
      "date": "2024-07-02",
      "value": 11328.35
    },
    {
      "date": "2024-07-19",
      "value": 11166.64
    },
    {
      "date": "2024-08-06",
      "value": 10444.21
    },
    {
      "date": "2024-08-22",
      "value": 10661.13
    },
    {
      "date": "2024-09-10",
      "value": 10868.92
    },
    {
      "date": "2024-09-26",
      "value": 11287.11
    },
    {
      "date": "2024-10-14",
      "value": 11577.03
    },
    {
      "date": "2024-10-30",
      "value": 11531.21
    },
    {
      "date": "2024-11-15",
      "value": 11576.18
    },
    {
      "date": "2024-12-04",
      "value": 11848.31
    },
    {
      "date": "2024-12-20",
      "value": 11898.9
    },
    {
      "date": "2025-01-10",
      "value": 11684.33
    },
    {
      "date": "2025-01-29",
      "value": 12287.27
    },
    {
      "date": "2025-02-14",
      "value": 12349.34
    },
    {
      "date": "2025-03-05",
      "value": 12001.88
    },
    {
      "date": "2025-03-21",
      "value": 11915.29
    },
    {
      "date": "2025-04-08",
      "value": 11772.12
    },
    {
      "date": "2025-04-25",
      "value": 13056.32
    },
    {
      "date": "2025-05-13",
      "value": 13184.96
    },
    {
      "date": "2025-05-30",
      "value": 13184.96
    },
    {
      "date": "2025-06-17",
      "value": 13332.36
    },
    {
      "date": "2025-07-07",
      "value": 13826.5
    },
    {
      "date": "2025-07-23",
      "value": 13852.72
    },
    {
      "date": "2025-08-08",
      "value": 14197.19
    },
    {
      "date": "2025-08-26",
      "value": 14336.67
    },
    {
      "date": "2025-09-12",
      "value": 14384.51
    },
    {
      "date": "2025-09-30",
      "value": 14466.92
    },
    {
      "date": "2025-10-16",
      "value": 14466.92
    },
    {
      "date": "2025-11-03",
      "value": 14779.98
    },
    {
      "date": "2025-11-19",
      "value": 14209.9
    },
    {
      "date": "2025-12-08",
      "value": 14704.41
    },
    {
      "date": "2025-12-24",
      "value": 15028.56
    },
    {
      "date": "2026-01-13",
      "value": 15127.95
    },
    {
      "date": "2026-01-30",
      "value": 15450.79
    },
    {
      "date": "2026-02-18",
      "value": 15593.3
    },
    {
      "date": "2026-03-06",
      "value": 15404.35
    },
    {
      "date": "2026-03-24",
      "value": 15367.92
    },
    {
      "date": "2026-04-10",
      "value": 15367.92
    },
    {
      "date": "2026-04-28",
      "value": 15560.69
    },
    {
      "date": "2026-05-14",
      "value": 15560.69
    },
    {
      "date": "2026-06-02",
      "value": 15560.69
    },
    {
      "date": "2026-06-18",
      "value": 15315.37
    },
    {
      "date": "2026-07-08",
      "value": 15562.14
    },
    {
      "date": "2026-07-24",
      "value": 15833.55
    },
    {
      "date": "2026-08-11",
      "value": 16786.11
    },
    {
      "date": "2026-08-27",
      "value": 16832.55
    },
    {
      "date": "2026-09-15",
      "value": 16845.27
    },
    {
      "date": "2026-10-01",
      "value": 16774.17
    },
    {
      "date": "2026-10-19",
      "value": 16937.77
    },
    {
      "date": "2026-11-04",
      "value": 17000.96
    },
    {
      "date": "2026-11-20",
      "value": 16786.12
    }
  ],
  "buy_hold_curve": [
    {
      "date": "2023-12-20",
      "value": 10000.0
    },
    {
      "date": "2024-01-09",
      "value": 10120.02
    },
    {
      "date": "2024-01-26",
      "value": 10408.96
    },
    {
      "date": "2024-02-13",
      "value": 10551.4
    },
    {
      "date": "2024-03-01",
      "value": 10952.25
    },
    {
      "date": "2024-03-19",
      "value": 11047.54
    },
    {
      "date": "2024-04-05",
      "value": 11105.81
    },
    {
      "date": "2024-04-23",
      "value": 10832.04
    },
    {
      "date": "2024-05-09",
      "value": 11143.09
    },
    {
      "date": "2024-05-28",
      "value": 11349.6
    },
    {
      "date": "2024-06-13",
      "value": 11620.37
    },
    {
      "date": "2024-07-02",
      "value": 11798.84
    },
    {
      "date": "2024-07-19",
      "value": 11798.41
    },
    {
      "date": "2024-08-06",
      "value": 11221.59
    },
    {
      "date": "2024-08-22",
      "value": 11953.79
    },
    {
      "date": "2024-09-10",
      "value": 11794.11
    },
    {
      "date": "2024-09-26",
      "value": 12337.1
    },
    {
      "date": "2024-10-14",
      "value": 12596.21
    },
    {
      "date": "2024-10-30",
      "value": 12503.3
    },
    {
      "date": "2024-11-15",
      "value": 12627.04
    },
    {
      "date": "2024-12-04",
      "value": 13099.35
    },
    {
      "date": "2024-12-20",
      "value": 12786.33
    },
    {
      "date": "2025-01-10",
      "value": 12555.76
    },
    {
      "date": "2025-01-29",
      "value": 13016.91
    },
    {
      "date": "2025-02-14",
      "value": 13187.56
    },
    {
      "date": "2025-03-05",
      "value": 12611.35
    },
    {
      "date": "2025-03-21",
      "value": 12235.35
    },
    {
      "date": "2025-04-08",
      "value": 10770.97
    },
    {
      "date": "2025-04-25",
      "value": 11945.95
    },
    {
      "date": "2025-05-13",
      "value": 12731.3
    },
    {
      "date": "2025-05-30",
      "value": 12786.62
    },
    {
      "date": "2025-06-17",
      "value": 12963.21
    },
    {
      "date": "2025-07-07",
      "value": 13505.25
    },
    {
      "date": "2025-07-23",
      "value": 13799.64
    },
    {
      "date": "2025-08-08",
      "value": 13864.27
    },
    {
      "date": "2025-08-26",
      "value": 14037.9
    },
    {
      "date": "2025-09-12",
      "value": 14304.45
    },
    {
      "date": "2025-09-30",
      "value": 14535.46
    },
    {
      "date": "2025-10-16",
      "value": 14414.58
    },
    {
      "date": "2025-11-03",
      "value": 14909.88
    },
    {
      "date": "2025-11-19",
      "value": 14458.01
    },
    {
      "date": "2025-12-08",
      "value": 14916.21
    },
    {
      "date": "2025-12-24",
      "value": 15108.0
    },
    {
      "date": "2026-01-13",
      "value": 15182.18
    },
    {
      "date": "2026-01-30",
      "value": 15142.79
    },
    {
      "date": "2026-02-18",
      "value": 15018.49
    },
    {
      "date": "2026-03-06",
      "value": 14714.09
    },
    {
      "date": "2026-03-24",
      "value": 14332.96
    },
    {
      "date": "2026-04-10",
      "value": 14909.63
    },
    {
      "date": "2026-04-28",
      "value": 15616.87
    },
    {
      "date": "2026-05-14",
      "value": 16417.36
    },
    {
      "date": "2026-06-02",
      "value": 16667.52
    },
    {
      "date": "2026-06-18",
      "value": 16428.2
    },
    {
      "date": "2026-07-08",
      "value": 16398.72
    },
    {
      "date": "2026-07-24",
      "value": 16256.38
    },
    {
      "date": "2026-08-11",
      "value": 16952.23
    },
    {
      "date": "2026-08-27",
      "value": 16964.11
    },
    {
      "date": "2026-09-15",
      "value": 16662.5
    },
    {
      "date": "2026-10-01",
      "value": 16849.43
    },
    {
      "date": "2026-10-19",
      "value": 16904.35
    },
    {
      "date": "2026-11-04",
      "value": 16911.63
    },
    {
      "date": "2026-11-20",
      "value": 15213.43
    }
  ],
  "ml_takeaways": [
    "A Decision Tree recursively splits features (RSI, SMA ratios, volatility\u2026) to separate buy/sell/hold.",
    "We use a chronological split and TimeSeriesSplit so future bars never leak into training.",
    "class_weight='balanced' counters the dominance of hold / mild-move days.",
    "max_depth and min_samples_leaf are the main regularizers against overfitting noisy markets.",
    "Directional accuracy alone is weak edge; the long/flat backtest shows whether signals are usable."
  ],
  "tree_rules_preview": "|--- volatility_10 <= 0.01\n|   |--- return_10d <= 0.00\n|   |   |--- sma_ratio_20 <= -0.01\n|   |   |   |--- class: 1\n|   |   |--- sma_ratio_20 >  -0.01\n|   |   |   |--- volatility_20 <= 0.00\n|   |   |   |   |--- volume_zscore_20 <= -0.11\n|   |   |   |   |   |--- class: 0\n|   |   |   |   |--- volume_zscore_20 >  -0.11\n|   |   |   |   |   |--- class: -1\n|   |   |   |--- volatility_20 >  0.00\n|   |   |   |   |--- sma_ratio_50 <= 0.01\n|   |   |   |   |   |--- class: -1\n|   |   |   |   |--- sma_ratio_50 >  0.01\n|   |   |   |   |   |--- class: 1\n|   |--- return_10d >  0.00\n|   |   |--- macd <= 0.01\n|   |   |   |--- volume_zscore_20 <= -1.00\n|   |   |   |   |--- class: 0\n|   |   |   |--- volume_zscore_20 >  -1.00\n|   |   |   |   |--- return_10d <= 0.02\n|   |   |   |   |   |--- class: 0\n|   |   |   |   |--- return_10d >  0.02\n|   |   |   |   |   |--- class: 0\n|   |   |--- macd >  0.01\n|   |   |   |--- high_low_range <= 0.01\n|   |   |   |   |--- volatility_10 <= 0.00\n|   |   |   |   |   |--- class: 0"
};
