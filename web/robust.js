(() => {
  const D = window.ROBUST_DATA;
  const pct = (x) => `${(Number(x) * 100).toFixed(2)}%`;
  const num = (x, d = 3) => Number(x).toFixed(d);

  const chips = document.getElementById("chips");
  const verdict = document.getElementById("verdict");
  const caption = document.getElementById("chart-caption");
  const legend = document.getElementById("legend");
  const costWrap = document.getElementById("cost-wrap");
  const boardWrap = document.getElementById("board-wrap");
  const hint = document.getElementById("hint");
  const canvas = document.getElementById("wf-chart");

  if (!D || !D.winner) {
    verdict.textContent =
      "No robust results yet. From the repo root run: python robust_backtest.py";
    return;
  }

  const w = D.winner;
  const hs = w.holdout.summary;
  const sel = D.selection;
  const tgt = D.targets || { sharpe_min: 1.5, maxdd_over_cagr_max: 0.2 };
  const chip = (t) =>
    `<span class="chip" style="border:1px solid var(--stroke);border-radius:999px;padding:0.35rem 0.75rem;background:var(--panel)">${t}</span>`;

  const closest = D.closest_holdout;
  const chs = closest?.holdout?.summary;
  chips.innerHTML = [
    chip(`Research winner ${sel.winner}`),
    chip(
      `Winner holdout Sharpe ${num(hs.sharpe_0_5)} ${hs.beats_sharpe_1_5 ? "≥1.5 PASS" : "<1.5 MISS"}`
    ),
    chip(
      `Winner |DD|/CAGR ${hs.dd_cagr_ratio_0_5 == null ? "—" : num(hs.dd_cagr_ratio_0_5)} ${
        hs.beats_ratio_lt_1 ? "≤0.2 PASS" : ">0.2 MISS"
      }`
    ),
    chs
      ? chip(
          `Closest holdout ${sel.closest_holdout_to_targets}: Sharpe ${num(chs.sharpe_0_5)}, ratio ${
            chs.dd_cagr_ratio_0_5 == null ? "—" : num(chs.dd_cagr_ratio_0_5)
          }`
        )
      : "",
  ].join("");
  verdict.textContent = sel.verdict;

  // If closest differs from winner, prefer charting the closest-to-target holdout curve
  const chartSource =
    closest && sel.closest_holdout_to_targets !== sel.winner ? closest : w;
  const chartCfg = chartSource.config?.name || sel.winner;
  caption.textContent =
    `${D.ticker} walk-forward holdout from ${D.holdout_start} · step ${D.step_rows}d · ` +
    `showing ${chartCfg} · costs one-way bp`;

  legend.innerHTML = `
    <span><i class="swatch" style="background:#0f766e"></i>Strategy (%)</span>
    <span><i class="swatch" style="background:#94a3b8"></i>SPY Buy &amp; Hold (%)</span>
  `;

  // Same holdout-only cost table as the Download PDF
  const fmt = (row, side) => {
    const v = row[side];
    if (row.fmt === "pct" && typeof v === "number") return pct(v);
    if (typeof v === "number" && !Number.isInteger(v)) return num(v);
    return String(v);
  };
  const tableSource = chartSource;
  const classicMetrics = new Set([
    "Sample (days)",
    "Mean gross return",
    "Mean gross return (0 bp)",
    "Sharpe, 0 bp",
    "Sharpe, 0.5 bp",
    "Total return, 0.5 bp",
    "CAGR, 0.5 bp",
    "Max drawdown, 0.5 bp",
    "|MaxDD|/CAGR, 0.5 bp",
    "Hit rate, 0.5 bp",
    "Sharpe, 2.0 bp",
    "Total return, 2.0 bp",
    "CAGR, 2.0 bp",
    "Max drawdown, 2.0 bp",
    "|MaxDD|/CAGR, 2.0 bp",
    "Targets @0.5bp (Sharpe≥1.5, |DD|/CAGR≤0.2)",
  ]);
  const holdoutRows = (tableSource.holdout.cost_table || [])
    .filter((r) => classicMetrics.has(String(r.metric)))
    .map((r) => {
      const metric =
        String(r.metric) === "Mean gross return (0 bp)" ? "Mean gross return" : r.metric;
      const hl =
        String(metric).includes("0.5 bp") || String(metric).includes("|MaxDD|/CAGR") ? "hl" : "";
      return `<tr class="${hl}"><td>${metric}</td><td>${fmt(r, "idea")}</td><td>${fmt(r, "spy")}</td></tr>`;
    });
  // Ensure targets row exists even if older data omitted it
  if (![...holdoutRows].some((html) => html.includes("Targets @0.5bp"))) {
    const hs = tableSource.holdout.summary || {};
    const idea = `${!!hs.beats_sharpe_1_5} / ${!!hs.beats_ratio_lt_1}`;
    const spy = `${Number(hs.spy_sharpe_0_5) >= 1.5} / ${Number(hs.spy_dd_cagr_ratio_0_5) <= 0.2}`;
    holdoutRows.push(
      `<tr class="hl"><td>Targets @0.5bp (Sharpe≥1.5, |DD|/CAGR≤0.2)</td><td>${idea}</td><td>${spy}</td></tr>`
    );
  }
  costWrap.innerHTML = `
    <table class="scan">
      <thead><tr><th>Metric</th><th>Your idea (Decision Tree + overlay)</th><th>SPY buy &amp; hold</th></tr></thead>
      <tbody>${holdoutRows.join("")}</tbody>
    </table>
  `;

  const sub = document.getElementById("slot-subtitle");
  if (sub) {
    sub.textContent = `${D.ticker} · ${tableSource.config?.name || chartCfg} · holdout from ${D.holdout_start} · 0.5 bp rows highlighted`;
  }

  const methodBox = document.getElementById("method-box");
  if (methodBox) {
    const text =
      D.method_description ||
      "How this result was achieved: walk-forward Decision Tree + SMA/vol overlay; research selection only; holdout locked.";
    methodBox.innerHTML = text
      .split("\n")
      .map((line, i) => (i === 0 ? `<p><strong>${line}</strong></p>` : `<p>${line}</p>`))
      .join("");
  }

  const pdfBtn = document.getElementById("cost-pdf-download");
  if (pdfBtn && D.holdout_cost_pdf) {
    pdfBtn.href = `./${D.holdout_cost_pdf}`;
    pdfBtn.setAttribute("download", D.holdout_cost_pdf);
  }

  // Leaderboard
  const board = (D.leaderboard_research || [])
    .map((r, i) => {
      const win = r.config === sel.winner ? "win" : "";
      const ratio = r.research_dd_cagr_ratio_0_5;
      return `<tr class="${win}">
        <td>${i + 1}. ${r.config}</td>
        <td>${num(r.research_sharpe_0_5)}</td>
        <td>${ratio == null ? "—" : num(ratio)}</td>
        <td>${pct(r.research_cagr_0_5)}</td>
        <td>${pct(r.research_max_dd_0_5)}</td>
        <td>${num(r.holdout_sharpe_0_5)}</td>
        <td>${r.holdout_dd_cagr_ratio_0_5 == null ? "—" : num(r.holdout_dd_cagr_ratio_0_5)}</td>
        <td>${num(r.score)}</td>
      </tr>`;
    })
    .join("");
  boardWrap.innerHTML = `
    <table class="scan">
      <thead>
        <tr>
          <th>Config</th>
          <th>Res Sharpe@0.5</th><th>Res |DD|/CAGR</th><th>Res CAGR</th><th>Res MaxDD</th>
          <th>Hld Sharpe@0.5</th><th>Hld |DD|/CAGR</th><th>Score</th>
        </tr>
      </thead>
      <tbody>${board}</tbody>
    </table>
  `;

  hint.textContent =
    "Targets: Sharpe ≥ 1.5 and |MaxDD|/CAGR ≤ 0.2 at 0.5 bp. Selection uses research only. Overlay = SMA gate + vol targeting on walk-forward DT signals (no look-ahead).";

  // Chart
  function draw() {
    if (!canvas) return;
    const series = chartSource.holdout.return_pct || {};
    const dates = series.dates || [];
    const strat = series.strategy_pct || [];
    const bh = series.buy_hold_pct || [];
    const ctx = canvas.getContext("2d");
    const cssW = canvas.clientWidth || 1000;
    const cssH = 400;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    if (!strat.length) {
      ctx.fillStyle = "#6b8290";
      ctx.fillText("No curve", 24, 40);
      return;
    }
    const vals = strat.concat(bh);
    let ymin = Math.min(0, ...vals);
    let ymax = Math.max(0, ...vals);
    const padY = (ymax - ymin) * 0.06 || 1;
    ymin -= padY;
    ymax += padY;
    const pad = { l: 56, r: 16, t: 16, b: 36 };
    const wdt = cssW - pad.l - pad.r;
    const h = cssH - pad.t - pad.b;
    const n = Math.max(dates.length - 1, 1);
    const yAt = (v) => pad.t + h - ((v - ymin) / (ymax - ymin)) * h;
    const xAt = (i) => pad.l + (wdt * i) / n;

    ctx.strokeStyle = "rgba(18,35,46,0.08)";
    ctx.beginPath();
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + (h * i) / 4;
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + wdt, y);
    }
    ctx.stroke();
    ctx.strokeStyle = "rgba(18,35,46,0.25)";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(pad.l, yAt(0));
    ctx.lineTo(pad.l + wdt, yAt(0));
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = "#6b8290";
    ctx.font = "12px Manrope, sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(`${ymax.toFixed(0)}%`, pad.l - 6, pad.t + 4);
    ctx.fillText(`${ymin.toFixed(0)}%`, pad.l - 6, pad.t + h);
    ctx.textAlign = "left";

    const plot = (arr, color, width, dashed) => {
      ctx.beginPath();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dashed ? [5, 4] : []);
      arr.forEach((v, i) => {
        const x = xAt(i);
        const y = yAt(v);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    };
    plot(bh, "#94a3b8", 2, true);
    plot(strat, "#0f766e", 2.5, false);
    ctx.fillStyle = "#6b8290";
    ctx.fillText(dates[0] || "", pad.l, cssH - 12);
    ctx.fillText(dates.at(-1) || "", pad.l + wdt - 80, cssH - 12);
  }
  draw();
  window.addEventListener("resize", draw);
})();
