(() => {
  const D = window.SCAN_DATA;
  const R = window.ROBUST_DATA;
  // Guard: if robust_data.js failed to load, SPY panel stays on old scan backtest.
  const money = (n) =>
    Number(n).toLocaleString(undefined, {
      style: "currency",
      currency: "USD",
      maximumFractionDigits: 2,
    });
  const pct = (x) => `${(Number(x) * 100).toFixed(2)}%`;
  const num = (x, d = 3) => Number(x).toFixed(d);

  const chips = document.getElementById("chips");
  const meta = document.getElementById("meta");
  const wrap = document.getElementById("table-wrap");
  const hint = document.getElementById("hint");
  const equityNote = document.getElementById("equity-note");
  const canvas = document.getElementById("spy-equity");
  const legend = document.getElementById("spy-legend");
  const compareWrap = document.getElementById("compare-wrap");
  const chartCaption = document.getElementById("spy-chart-caption");

  // Prefer closest-holdout robust result for SPY chart + metrics
  const robustSrc =
    R &&
    (R.closest_holdout && R.selection?.closest_holdout_to_targets !== R.selection?.winner
      ? R.closest_holdout
      : R?.closest_holdout || R?.winner);

  if (!D || !Array.isArray(D.results)) {
    meta.textContent =
      "还没有扫描结果。请先在项目根目录运行：python scan.py ，然后刷新本页。";
    hint.textContent = "命令示例：python scan.py";
  } else {
    const c = D.counts || {};
    chips.innerHTML = `
      <span class="chip buy">买入 ${c.buy ?? 0}</span>
      <span class="chip">持有 ${c.hold ?? 0}</span>
      <span class="chip sell">卖出 ${c.sell ?? 0}</span>
      <span class="chip">成功 ${D.n_ok}/${D.n_requested}</span>
      ${
        robustSrc
          ? `<span class="chip">SPY robust: ${robustSrc.config?.name || R.selection?.closest_holdout_to_targets}</span>`
          : ""
      }
    `;

    meta.textContent =
      `扫描时间（UTC） ${D.scanned_at_utc} · 数据源 Alpaca · ` +
      `标签：${D.horizon_days} 日涨跌超过 ±${pct(D.threshold)} · ` +
      `回测股数 ${D.shares}` +
      (robustSrc
        ? ` · SPY 图/表已切换为 robust closest holdout @0.5bp`
        : "");
  }

  const spyRow = D?.results?.find((r) => r.ticker === "SPY");

  function robustSeries() {
    const series = robustSrc?.holdout?.return_pct || {};
    return {
      dates: series.dates || [],
      strategy: series.strategy_pct || [],
      buyHold: series.buy_hold_pct || [],
    };
  }

  function scanSeries(r) {
    const ec = r?.equity_compare || {};
    if (ec.strategy_pct?.length) {
      return {
        dates: ec.dates,
        strategy: ec.strategy_pct,
        buyHold: ec.buy_hold_pct || [],
      };
    }
    return { dates: [], strategy: [], buyHold: [] };
  }

  function drawSpyChart() {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const cssW = canvas.clientWidth || 1000;
    const cssH = 420;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const series = robustSrc ? robustSeries() : scanSeries(spyRow);
    const vals = series.strategy.concat(series.buyHold);
    if (!vals.length) {
      ctx.fillStyle = "#6b8290";
      ctx.font = "14px Manrope, sans-serif";
      ctx.fillText(
        robustSrc
          ? "No robust holdout curve yet. Run: python robust_backtest.py"
          : "扫描结果中没有 SPY 曲线。请重跑 python scan.py。",
        24,
        40
      );
      return;
    }

    let ymin = Math.min(0, ...vals);
    let ymax = Math.max(0, ...vals);
    const padY = (ymax - ymin) * 0.06 || 1;
    ymin -= padY;
    ymax += padY;

    const pad = { l: 56, r: 16, t: 20, b: 36 };
    const w = cssW - pad.l - pad.r;
    const h = cssH - pad.t - pad.b;
    const n = Math.max(series.dates.length - 1, 1);

    ctx.strokeStyle = "rgba(18,35,46,0.08)";
    ctx.beginPath();
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + (h * i) / 4;
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + w, y);
    }
    ctx.stroke();

    const yAt = (v) => pad.t + h - ((v - ymin) / (ymax - ymin)) * h;
    const xAt = (i) => pad.l + (w * i) / n;

    ctx.strokeStyle = "rgba(18,35,46,0.25)";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(pad.l, yAt(0));
    ctx.lineTo(pad.l + w, yAt(0));
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = "#6b8290";
    ctx.font = "12px Manrope, sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(`${ymax.toFixed(0)}%`, pad.l - 6, pad.t + 4);
    ctx.fillText(`${ymin.toFixed(0)}%`, pad.l - 6, pad.t + h);
    ctx.fillText("0%", pad.l - 6, yAt(0) + 4);
    ctx.textAlign = "left";

    const plot = (arr, color, width, dashed) => {
      if (!arr.length) return;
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

    plot(series.buyHold, "#94a3b8", 2, true);
    plot(series.strategy, "#0f766e", 2.5, false);

    ctx.fillStyle = "#6b8290";
    ctx.fillText(String(series.dates[0] || ""), pad.l, cssH - 12);
    ctx.fillText(String(series.dates.at(-1) || ""), pad.l + w - 80, cssH - 12);

    const cfgName = robustSrc?.config?.name || "scan SPY DT";
    if (legend) {
      legend.innerHTML = `
        <span><i class="swatch" style="background:#0f766e"></i>${cfgName}</span>
        <span><i class="swatch" style="background:#94a3b8"></i>SPY Buy &amp; Hold</span>
      `;
    }

    if (chartCaption && robustSrc) {
      chartCaption.textContent =
        `SPY walk-forward holdout from ${R.holdout_start} · showing ${cfgName} · costs one-way bp`;
    }

    if (robustSrc) {
      const hs = robustSrc.holdout.summary || {};
      equityNote.textContent =
        `Holdout ${R.holdout_start} → · Sharpe@0.5bp ${num(hs.sharpe_0_5)} · ` +
        `CAGR ${pct(hs.cagr_0_5)} · MaxDD ${pct(hs.max_dd_0_5)} · |DD|/CAGR ${num(hs.dd_cagr_ratio_0_5)}`;
    } else if (spyRow) {
      const bt = spyRow.backtest || {};
      equityNote.textContent =
        `SPY 持有期 ${bt.test_start || ""} → ${bt.test_end || ""} · ` +
        `策略累计 ${pct(bt.total_return ?? 0)} / CAGR ${pct(bt.cagr ?? 0)}`;
    }
  }

  drawSpyChart();
  window.addEventListener("resize", drawSpyChart);

  if (compareWrap) {
    if (robustSrc) {
      const hs = robustSrc.holdout.summary || {};
      const ideaPass = `${!!hs.beats_sharpe_1_5} / ${!!hs.beats_ratio_lt_1}`;
      const spyPass = `${Number(hs.spy_sharpe_0_5) >= 1.5} / ${Number(hs.spy_dd_cagr_ratio_0_5) <= 0.2}`;
      compareWrap.innerHTML = `
        <table class="scan">
          <thead>
            <tr>
              <th>Metric</th>
              <th>Your idea (DT + overlay)</th>
              <th>SPY buy &amp; hold</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>Config</td><td colspan="2">${robustSrc.config?.name || "—"}</td></tr>
            <tr class="hl"><td>Sharpe, 0.5 bp</td><td>${num(hs.sharpe_0_5)}</td><td>${num(hs.spy_sharpe_0_5)}</td></tr>
            <tr class="hl"><td>Total return, 0.5 bp</td><td>${pct(hs.total_return_0_5)}</td><td>${pct((robustSrc.holdout.cost_table || []).find((r) => r.metric === "Total return, 0.5 bp")?.spy ?? 0)}</td></tr>
            <tr class="hl"><td>CAGR, 0.5 bp</td><td>${pct(hs.cagr_0_5)}</td><td>${pct(hs.spy_cagr_0_5)}</td></tr>
            <tr class="hl"><td>Max drawdown, 0.5 bp</td><td>${pct(hs.max_dd_0_5)}</td><td>${pct(hs.spy_max_dd_0_5)}</td></tr>
            <tr class="hl"><td>|MaxDD|/CAGR, 0.5 bp</td><td>${num(hs.dd_cagr_ratio_0_5)}</td><td>${num(hs.spy_dd_cagr_ratio_0_5)}</td></tr>
            <tr><td>Sharpe, 2.0 bp</td><td>${num(hs.sharpe_2)}</td><td>${num(hs.spy_sharpe_0_5)}</td></tr>
            <tr class="hl"><td>Targets @0.5bp (Sharpe≥1.5, |DD|/CAGR≤0.2)</td><td>${ideaPass}</td><td>${spyPass}</td></tr>
          </tbody>
        </table>
      `;
    } else if (spyRow) {
      const bt = spyRow.backtest || {};
      compareWrap.innerHTML = `
        <table class="scan">
          <thead>
            <tr>
              <th>指标</th>
              <th>Decision Tree（你的想法）</th>
              <th>SPY Buy &amp; Hold</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>CAGR</td><td>${pct(bt.cagr ?? 0)}</td><td>${pct(bt.buy_hold_cagr ?? 0)}</td></tr>
            <tr><td>Sharpe</td><td>${num(bt.sharpe ?? 0)}</td><td>${num(bt.buy_hold_sharpe ?? 0)}</td></tr>
            <tr><td>Max drawdown</td><td>${pct(bt.max_drawdown ?? 0)}</td><td>${pct(bt.buy_hold_max_drawdown ?? 0)}</td></tr>
          </tbody>
        </table>
      `;
    } else {
      compareWrap.innerHTML = `<p class="note">No SPY robust/scan result yet.</p>`;
    }
  }

  if (D && Array.isArray(D.results) && wrap) {
    const rows = D.results
      .map((r) => {
        const cls = r.signal_label === "buy" ? "buy" : r.signal_label === "sell" ? "sell" : "";
        const buyP = r.probabilities?.buy != null ? pct(r.probabilities.buy) : "—";
        const sellP = r.probabilities?.sell != null ? pct(r.probabilities.sell) : "—";
        const holdP = r.probabilities?.hold != null ? pct(r.probabilities.hold) : "—";
        const bt = r.backtest || {};
        return `<tr class="${cls}">
          <td><strong>${r.ticker}</strong><div class="mono">${r.as_of}</div></td>
          <td>${r.signal_label_zh}<div class="mono">${r.signal_label}</div></td>
          <td>${money(r.close)}</td>
          <td>买 ${buyP}<br/>持 ${holdP}<br/>卖 ${sellP}</td>
          <td>${pct(bt.total_return ?? 0)}<div class="mono">BH ${pct(bt.buy_hold_return ?? 0)}</div></td>
          <td class="mono">${num(bt.sharpe ?? 0, 2)}<div>CAGR ${pct(bt.cagr ?? 0)}</div></td>
          <td>${r.suggested_shares || 0}<div class="mono">${money(r.suggested_notional || 0)}</div></td>
          <td class="mono">${r.holdout_accuracy ?? "—"}</td>
        </tr>`;
      })
      .join("");

    wrap.innerHTML = `
      <table class="scan">
        <thead>
          <tr>
            <th>代码 / 日期</th>
            <th>信号</th>
            <th>收盘价</th>
            <th>概率</th>
            <th>总收益 / BH</th>
            <th>Sharpe / CAGR</th>
            <th>建议股数 / 金额</th>
            <th>样本外准确率</th>
          </tr>
        </thead>
        <tbody>${rows || `<tr><td colspan="8">没有结果</td></tr>`}</tbody>
      </table>
    `;
  }

  if (hint) {
    hint.textContent = robustSrc
      ? "上方 SPY 图/表 = robust closest holdout（与 robust.html / PDF 一致）。下方表格仍是多标的扫描信号。"
      : "说明：上方收益图只展示 SPY。下方表格仍是多标的扫描信号。先跑 python robust_backtest.py 可同步当前结果。";
  }
})();
