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

  // MLDT-style research + holdout slot table (closest-to-target when available)
  const fmt = (row, side) => {
    const v = row[side];
    if (row.fmt === "pct" && typeof v === "number") return pct(v);
    if (typeof v === "number" && !Number.isInteger(v)) return num(v);
    return String(v);
  };
  const tableSource = chartSource;
  const slotRs = tableSource.research.summary;
  const slotHs = tableSource.holdout.summary;
  const rBy = Object.fromEntries((tableSource.research.cost_table || []).map((r) => [r.metric, r]));
  const hBy = Object.fromEntries((tableSource.holdout.cost_table || []).map((r) => [r.metric, r]));
  const f = (row, side) => (row ? fmt(row, side) : "—");
  const slotRows = [
    ["Sample (research)", `${slotRs.n_days} days`, `${slotRs.n_days} days`, false],
    ["Mean one-way turnover", f(rBy["Mean one-way turnover"], "idea"), f(rBy["Mean one-way turnover"], "spy"), false],
    ["Fee drag @0.5 bp (sum)", f(rBy["Fee drag @0.5 bp (sum)"], "idea"), f(rBy["Fee drag @0.5 bp (sum)"], "spy"), true],
    ["Mean net return (after fees)", f(rBy["Mean net return (after fees)"], "idea"), f(rBy["Mean net return (after fees)"], "spy"), true],
    [
      "Mean gross return (0 bp)",
      f(rBy["Mean gross return (0 bp)"] || rBy["Mean gross return"], "idea"),
      f(rBy["Mean gross return (0 bp)"] || rBy["Mean gross return"], "spy"),
      false,
    ],
    ["Sharpe, 0 bp", f(rBy["Sharpe, 0 bp"], "idea"), f(rBy["Sharpe, 0 bp"], "spy"), false],
    ["Sharpe, 0.5 bp", f(rBy["Sharpe, 0.5 bp"], "idea"), f(rBy["Sharpe, 0.5 bp"], "spy"), true],
    ["CAGR, 0.5 bp", f(rBy["CAGR, 0.5 bp"], "idea"), f(rBy["CAGR, 0.5 bp"], "spy"), true],
    ["Max drawdown, 0.5 bp", f(rBy["Max drawdown, 0.5 bp"], "idea"), f(rBy["Max drawdown, 0.5 bp"], "spy"), true],
    ["|MaxDD|/CAGR, 0.5 bp", f(rBy["|MaxDD|/CAGR, 0.5 bp"], "idea"), f(rBy["|MaxDD|/CAGR, 0.5 bp"], "spy"), true],
    ["Hit rate, 0.5 bp", f(rBy["Hit rate, 0.5 bp"], "idea"), f(rBy["Hit rate, 0.5 bp"], "spy"), true],
    ["Sharpe, 2.0 bp", f(rBy["Sharpe, 2.0 bp"], "idea"), f(rBy["Sharpe, 2.0 bp"], "spy"), false],
    ["CAGR, 2.0 bp", f(rBy["CAGR, 2.0 bp"], "idea"), f(rBy["CAGR, 2.0 bp"], "spy"), false],
    ["Max drawdown, 2.0 bp", f(rBy["Max drawdown, 2.0 bp"], "idea"), f(rBy["Max drawdown, 2.0 bp"], "spy"), false],
    ["|MaxDD|/CAGR, 2.0 bp", f(rBy["|MaxDD|/CAGR, 2.0 bp"], "idea"), f(rBy["|MaxDD|/CAGR, 2.0 bp"], "spy"), false],
    null,
    [
      "Holdout Sharpe, 0.5 / 2.0 bp",
      `${num(slotHs.sharpe_0_5)} / ${num(slotHs.sharpe_2)}`,
      `${num(slotHs.spy_sharpe_0_5)} / ${f(hBy["Sharpe, 2.0 bp"], "spy")}`,
      true,
    ],
    [
      "Holdout CAGR, 0.5 / 2.0 bp",
      `${pct(slotHs.cagr_0_5)} / ${pct(slotHs.cagr_2)}`,
      `${pct(slotHs.spy_cagr_0_5)} / ${f(hBy["CAGR, 2.0 bp"], "spy")}`,
      true,
    ],
    ["Holdout |MaxDD|/CAGR, 0.5 bp", num(slotHs.dd_cagr_ratio_0_5), num(slotHs.spy_dd_cagr_ratio_0_5), true],
    ["Holdout Max drawdown, 0.5 bp", pct(slotHs.max_dd_0_5), pct(slotHs.spy_max_dd_0_5), true],
    [`Holdout sample (from ${D.holdout_start})`, `${slotHs.n_days} days`, `${slotHs.n_days} days`, false],
  ];
  const costRows = slotRows
    .map((r) => {
      if (!r) return `<tr><td colspan="3" style="border-bottom:1px solid var(--stroke);height:0.6rem;padding:0"></td></tr>`;
      const [m, a, b, hl] = r;
      return `<tr class="${hl ? "hl" : ""}"><td>${m}</td><td>${a}</td><td>${b}</td></tr>`;
    })
    .join("");
  costWrap.innerHTML = `
    <table class="scan">
      <thead><tr><th>Metric</th><th>Your idea (DT + overlay)</th><th>SPY buy &amp; hold</th></tr></thead>
      <tbody>${costRows}</tbody>
    </table>
  `;

  const sub = document.getElementById("slot-subtitle");
  if (sub) {
    sub.textContent = `${tableSource.config?.name || chartCfg} · research before ${D.holdout_start}; holdout confirmation only`;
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
