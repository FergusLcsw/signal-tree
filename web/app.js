(function () {
  const D = window.MODEL_DATA;
  if (!D) return;

  const pct = (x) => `${(x * 100).toFixed(1)}%`;
  const money = (x) =>
    `$${Math.round(x).toLocaleString(undefined, { maximumFractionDigits: 0 })}`;

  document.getElementById("nav-range").textContent = `${D.test_start} → ${D.test_end}`;

  const strip = document.getElementById("stat-strip");
  const stats = [
    { label: "Test accuracy", value: pct(D.test.accuracy), tone: "warn" },
    { label: "Strategy CAGR", value: pct(D.backtest.cagr ?? D.backtest.total_return), tone: "good" },
    { label: "Sharpe", value: D.backtest.sharpe.toFixed(2), tone: "good" },
    { label: "Max DD", value: pct(D.backtest.max_drawdown), tone: "warn" },
  ];
  strip.innerHTML = stats
    .map(
      (s, i) =>
        `<div class="stat ${s.tone}" style="animation-delay:${i * 0.08}s"><span class="label">${s.label}</span><span class="value">${s.value}</span></div>`
    )
    .join("");

  const shares = D.shares || D.backtest.shares || 72;
  const stratDesc = D.strategy?.description
    || `Next-day ±${pct(D.threshold)} labels; long/flat with ${shares} shares.`;
  document.getElementById("accuracy-note").textContent =
    `${stratDesc} Test accuracy ${pct(D.test.accuracy)} (CV macro-F1 ≈ ${D.cv_macro_f1_mean.toFixed(3)}). ` +
    `72-share backtest return ${pct(D.backtest.total_return)} vs buy & hold ${pct(D.backtest.buy_hold_return)}; ` +
    `max drawdown ${pct(D.backtest.max_drawdown)} vs ${pct(D.backtest.buy_hold_max_drawdown)}; ` +
    `in market ${pct(D.backtest.time_in_market)} of days.`;

  document.getElementById("equity-caption").textContent =
    `Alpaca SPY daily · cumulative return % · ${shares} shares · ±${pct(D.threshold)} · ${D.test_start} to ${D.test_end}`;
  const reportNote = document.getElementById("report-note");
  if (reportNote) {
    reportNote.textContent =
      `Training report from Alpaca bars (1d ±${pct(D.threshold)}, ${shares} shares). ` +
      `Strategy CAGR ${pct(D.backtest.cagr ?? 0)} / Sharpe ${D.backtest.sharpe.toFixed(2)} / Max DD ${pct(D.backtest.max_drawdown)} ` +
      `vs SPY BH CAGR ${pct(D.backtest.buy_hold_cagr ?? 0)} / Max DD ${pct(D.backtest.buy_hold_max_drawdown)}.`;
  }

  document.getElementById("equity-legend").innerHTML = `
    <span><i class="swatch" style="background:var(--line-a)"></i>Decision Tree (%)</span>
    <span><i class="swatch" style="background:var(--line-b)"></i>SPY Buy &amp; Hold (%)</span>
  `;

  const paramTable = document.getElementById("param-summary-table");
  if (paramTable) {
    fillTable(paramTable, ["Parameter", "Your idea (Decision Tree)", "SPY buy & hold"], [
      ["Universe / ticker", "SPY only", "SPY"],
      ["Data source", "Alpaca daily bars", "Alpaca daily bars"],
      [
        "Label rule",
        `1-day close ±${pct(D.threshold)} → buy / hold / sell`,
        "—",
      ],
      [
        "Model",
        `DecisionTree max_depth=${D.max_depth}, min_samples_leaf=${D.min_samples_leaf}`,
        `Buy & hold ${shares} shares`,
      ],
      [
        "Position rule",
        `Long ${shares} shares on buy; flat on hold/sell`,
        `Always long ${shares} shares`,
      ],
      [
        "Full sample",
        `${D.date_start} → ${D.date_end} (${D.n_rows} rows)`,
        "same bars",
      ],
      [
        "Train / test",
        `${D.train.n_samples} / ${D.test.n_samples} chronological`,
        "—",
      ],
      [
        "Holdout window",
        `${D.test_start} → ${D.test_end} (${D.backtest.n_days} days)`,
        `${D.test_start} → ${D.test_end}`,
      ],
    ]);
  }

  const btRows = [
    ["Holdout sample", String(D.backtest.n_days), String(D.backtest.n_days)],
    ["Total return", pct(D.backtest.total_return), pct(D.backtest.buy_hold_return)],
    ["CAGR", pct(D.backtest.cagr ?? 0), pct(D.backtest.buy_hold_cagr ?? 0)],
    ["Sharpe (ann.)", D.backtest.sharpe.toFixed(3), D.backtest.buy_hold_sharpe.toFixed(3)],
    ["Max drawdown", pct(D.backtest.max_drawdown), pct(D.backtest.buy_hold_max_drawdown)],
    ["Time in market", pct(D.backtest.time_in_market), "100%"],
    ["Test accuracy", pct(D.test.accuracy), "—"],
    ["CV macro-F1 (train)", D.cv_macro_f1_mean.toFixed(3), "—"],
  ];
  fillTable(
    document.getElementById("backtest-table"),
    ["Metric", "Your idea (Decision Tree)", "SPY buy & hold"],
    btRows
  );

  document.getElementById("setup-box").innerHTML = `
    <p><strong>Notes</strong></p>
    <p>1. Labels: next-day close ±${pct(D.threshold)} → 买入 / 持有 / 卖出. Act tomorrow on today’s signal.</p>
    <p>2. Sharpe annualized with √252. CAGR uses holdout days / 252.</p>
    <p>3. Vs SPY BH: lower CAGR/Sharpe, shallower Max DD (tree flat ~${pct(1 - D.backtest.time_in_market)} of days).</p>
    <p>4. SPY-only holdout table — multi-ticker scan is separate.</p>
  `;

  const labelRows = Object.entries(D.label_counts).map(([label, count]) => [
    label,
    String(count),
    pct(count / D.n_rows),
  ]);
  fillTable(document.getElementById("label-table"), ["Class", "Count", "Share"], labelRows);

  const cm = D.confusion_matrix;
  fillTable(
    document.getElementById("cm-table"),
    ["actual", ...cm.labels],
    cm.labels.map((actual, i) => [actual, ...cm.matrix[i].map(String)])
  );

  document.getElementById("takeaways").innerHTML = D.ml_takeaways
    .map((t) => `<li>${escapeHtml(t)}</li>`)
    .join("");
  document.getElementById("rules").textContent = D.tree_rules_preview;

  const retCurve =
    D.return_pct_curve ||
    toReturnPct(D.equity_curve);
  const bhRetCurve =
    D.buy_hold_return_pct_curve ||
    toReturnPct(D.buy_hold_curve);
  drawEquityChart(document.getElementById("equity-chart"), retCurve, bhRetCurve);
  drawImportanceChart(document.getElementById("importance-chart"), D.feature_importances);
  drawCvChart(document.getElementById("cv-chart"), D.cv_macro_f1, D.cv_macro_f1_mean);

  function fillTable(table, headers, rows) {
    table.innerHTML =
      `<thead><tr>${headers.map((h) => `<th>${escapeHtml(h)}</th>`).join("")}</tr></thead>` +
      `<tbody>${rows
        .map((r) => `<tr>${r.map((c) => `<td>${escapeHtml(c)}</td>`).join("")}</tr>`)
        .join("")}</tbody>`;
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function toReturnPct(curve) {
    if (!curve?.length) return [];
    const base = curve[0].value;
    return curve.map((p) => ({
      date: p.date,
      value: base ? ((p.value / base - 1) * 100) : 0,
    }));
  }

  function drawEquityChart(canvas, equity, buyHold) {
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const cssW = canvas.clientWidth || 960;
    const cssH = 420;
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
    ctx.scale(dpr, dpr);

    const pad = { t: 24, r: 18, b: 36, l: 56 };
    const w = cssW - pad.l - pad.r;
    const h = cssH - pad.t - pad.b;
    const ys = equity.map((p) => p.value).concat(buyHold.map((p) => p.value));
    let yMin = Math.min(0, ...ys);
    let yMax = Math.max(0, ...ys);
    const padY = (yMax - yMin) * 0.06 || 1;
    yMin -= padY;
    yMax += padY;
    const n = equity.length;

    ctx.clearRect(0, 0, cssW, cssH);
    ctx.strokeStyle = "rgba(18,35,46,0.08)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + (h * i) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + w, y);
      ctx.stroke();
      const val = yMax - ((yMax - yMin) * i) / 4;
      ctx.fillStyle = cssVar("--muted");
      ctx.font = "12px Manrope, sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(`${val.toFixed(0)}%`, pad.l - 8, y + 4);
    }

    const xAt = (i) => pad.l + (w * i) / Math.max(n - 1, 1);
    const yAt = (v) => pad.t + h * (1 - (v - yMin) / (yMax - yMin));

    // zero line
    ctx.strokeStyle = "rgba(18,35,46,0.25)";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(pad.l, yAt(0));
    ctx.lineTo(pad.l + w, yAt(0));
    ctx.stroke();
    ctx.setLineDash([]);

    function path(series, color, width) {
      ctx.beginPath();
      series.forEach((p, i) => {
        const x = xAt(i);
        const y = yAt(p.value);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.lineJoin = "round";
      ctx.stroke();
    }

    path(buyHold, cssVar("--line-b"), 2);
    path(equity, cssVar("--line-a"), 2.5);

    ctx.fillStyle = cssVar("--muted");
    ctx.font = "12px Manrope, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(equity[0].date, pad.l, cssH - 12);
    ctx.textAlign = "right";
    ctx.fillText(equity[n - 1].date, pad.l + w, cssH - 12);
  }

  function drawImportanceChart(canvas, features) {
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const cssW = canvas.clientWidth || 480;
    const cssH = Math.max(280, features.length * 36 + 24);
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
    ctx.scale(dpr, dpr);

    const pad = { t: 8, r: 24, b: 8, l: 132 };
    const rowH = (cssH - pad.t - pad.b) / features.length;
    const max = Math.max(...features.map((f) => f.importance));

    features.forEach((f, i) => {
      const y = pad.t + i * rowH + rowH * 0.2;
      const barH = rowH * 0.55;
      const barW = ((cssW - pad.l - pad.r) * f.importance) / max;
      ctx.fillStyle = cssVar("--muted");
      ctx.font = "12px Manrope, sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(f.feature, pad.l - 10, y + barH * 0.75);
      ctx.fillStyle = "rgba(15,118,110,0.85)";
      roundRect(ctx, pad.l, y, Math.max(barW, 2), barH, 4);
      ctx.fill();
      ctx.fillStyle = cssVar("--ink-soft");
      ctx.textAlign = "left";
      ctx.fillText(f.importance.toFixed(3), pad.l + barW + 6, y + barH * 0.75);
    });
  }

  function drawCvChart(canvas, scores, mean) {
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    const cssW = canvas.clientWidth || 960;
    const cssH = 220;
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
    ctx.scale(dpr, dpr);

    const pad = { t: 24, r: 18, b: 36, l: 40 };
    const w = cssW - pad.l - pad.r;
    const h = cssH - pad.t - pad.b;
    const max = Math.max(...scores, mean) * 1.15;
    const gap = 18;
    const barW = (w - gap * (scores.length - 1)) / scores.length;

    scores.forEach((s, i) => {
      const x = pad.l + i * (barW + gap);
      const bh = (h * s) / max;
      const y = pad.t + h - bh;
      ctx.fillStyle = "rgba(15,118,110,0.8)";
      roundRect(ctx, x, y, barW, bh, 6);
      ctx.fill();
      ctx.fillStyle = cssVar("--muted");
      ctx.font = "12px Manrope, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(`Fold ${i + 1}`, x + barW / 2, cssH - 12);
      ctx.fillStyle = cssVar("--ink");
      ctx.fillText(s.toFixed(3), x + barW / 2, y - 8);
    });

    const my = pad.t + h - (h * mean) / max;
    ctx.strokeStyle = cssVar("--warn");
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.l, my);
    ctx.lineTo(pad.l + w, my);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = cssVar("--warn");
    ctx.textAlign = "right";
    ctx.fillText(`mean ${mean.toFixed(3)}`, pad.l + w, my - 6);
  }

  function roundRect(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }

  window.addEventListener("resize", () => {
    drawEquityChart(document.getElementById("equity-chart"), retCurve, bhRetCurve);
    drawImportanceChart(document.getElementById("importance-chart"), D.feature_importances);
    drawCvChart(document.getElementById("cv-chart"), D.cv_macro_f1, D.cv_macro_f1_mean);
  });
})();
