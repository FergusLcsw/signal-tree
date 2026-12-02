(() => {
  const D = window.SCAN_DATA;
  const money = (n) =>
    Number(n).toLocaleString(undefined, {
      style: "currency",
      currency: "USD",
      maximumFractionDigits: 2,
    });
  const pct = (x) => `${(Number(x) * 100).toFixed(1)}%`;
  const pctSigned = (x) => {
    const v = Number(x) * 100;
    const s = v >= 0 ? "+" : "";
    return `${s}${v.toFixed(1)}%`;
  };
  const num = (x, d = 2) => Number(x).toFixed(d);

  const chips = document.getElementById("chips");
  const meta = document.getElementById("meta");
  const wrap = document.getElementById("table-wrap");
  const hint = document.getElementById("hint");
  const toggles = document.getElementById("ticker-toggles");
  const equityNote = document.getElementById("equity-note");
  const canvas = document.getElementById("multi-equity");
  const spyBox = document.getElementById("spy-benchmark");
  const compareWrap = document.getElementById("compare-wrap");

  if (!D || !Array.isArray(D.results)) {
    meta.textContent =
      "还没有扫描结果。请先在项目根目录运行：python scan.py ，然后刷新本页。";
    hint.textContent = "命令示例：python scan.py";
    return;
  }

  const c = D.counts || {};
  chips.innerHTML = `
    <span class="chip buy">买入 ${c.buy ?? 0}</span>
    <span class="chip">持有 ${c.hold ?? 0}</span>
    <span class="chip sell">卖出 ${c.sell ?? 0}</span>
    <span class="chip">成功 ${D.n_ok}/${D.n_requested}</span>
  `;

  meta.textContent =
    `扫描时间（UTC） ${D.scanned_at_utc} · 数据源 Alpaca · ` +
    `标签：${D.horizon_days} 日涨跌超过 ±${pct(D.threshold)} · ` +
    `回测股数 ${D.shares}`;

  const spy = D.spy_benchmark;
  if (spyBox) {
    if (spy) {
      spyBox.innerHTML = `
        <div class="section-head">
          <h2>SPY 基准（买入持有）</h2>
          <p>各标的策略与 SPY 买入持有对比：CAGR、最大回撤、夏普。</p>
        </div>
        <div class="chips">
          <span class="chip">SPY 总收益 ${pct(spy.total_return)}</span>
          <span class="chip">SPY CAGR ${pct(spy.cagr)}</span>
          <span class="chip">SPY Max DD ${pct(spy.max_drawdown)}</span>
          <span class="chip">SPY Sharpe ${num(spy.sharpe)}</span>
          <span class="chip mono">${spy.test_start} → ${spy.test_end}</span>
        </div>
      `;
    } else {
      spyBox.innerHTML =
        `<p class="note">宇宙中没有 SPY，无法对比基准。请在 universe.txt 加入 SPY 后重跑 scan.py。</p>`;
    }
  }

  const withEquity = D.results.filter(
    (r) => (r.equity_compare?.strategy_pct || r.equity_compare?.strategy)?.length
  );
  const preferred = ["SPY", "QQQ", "IWM", "AAPL", "MSFT", "NVDA"];
  const selected = new Set();
  for (const t of preferred) {
    if (withEquity.some((r) => r.ticker === t)) selected.add(t);
  }
  for (const r of withEquity) {
    if (selected.size >= 6) break;
    selected.add(r.ticker);
  }

  const palette = [
    "#0f766e",
    "#b45309",
    "#1d4ed8",
    "#be123c",
    "#7c3aed",
    "#047857",
    "#0e7490",
    "#a16207",
    "#334155",
    "#c2410c",
  ];

  function seriesPct(r) {
    const ec = r.equity_compare || {};
    // Prefer new % fields; fall back if old normalized-100 data is present
    if (ec.strategy_pct?.length) {
      return {
        dates: ec.dates,
        strategy: ec.strategy_pct,
        buyHold: ec.buy_hold_pct || [],
      };
    }
    if (ec.strategy?.length) {
      const s0 = ec.strategy[0] || 100;
      const b0 = (ec.buy_hold && ec.buy_hold[0]) || 100;
      return {
        dates: ec.dates,
        strategy: ec.strategy.map((v) => ((v / s0 - 1) * 100)),
        buyHold: (ec.buy_hold || []).map((v) => ((v / b0 - 1) * 100)),
      };
    }
    return { dates: [], strategy: [], buyHold: [] };
  }

  function drawMultiEquity() {
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const cssW = canvas.clientWidth || 1000;
    const cssH = 420;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = cssW * dpr;
    canvas.height = cssH * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const series = withEquity.filter((r) => selected.has(r.ticker));
    if (!series.length) {
      ctx.fillStyle = "#6b8290";
      ctx.fillText("没有可绘制的收益曲线", 24, 40);
      return;
    }

    let ymin = Infinity;
    let ymax = -Infinity;
    const plotted = series.map((r) => ({ r, ...seriesPct(r) }));
    plotted.forEach((p) => {
      p.strategy.concat(p.buyHold).forEach((v) => {
        ymin = Math.min(ymin, v);
        ymax = Math.max(ymax, v);
      });
    });
    ymin = Math.min(ymin, 0);
    ymax = Math.max(ymax, 0);
    if (!(ymax > ymin)) {
      ymin = -5;
      ymax = 5;
    }
    const padY = (ymax - ymin) * 0.06 || 1;
    ymin -= padY;
    ymax += padY;

    const pad = { l: 56, r: 16, t: 20, b: 36 };
    const w = cssW - pad.l - pad.r;
    const h = cssH - pad.t - pad.b;

    ctx.strokeStyle = "rgba(18,35,46,0.08)";
    ctx.beginPath();
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + (h * i) / 4;
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + w, y);
    }
    ctx.stroke();

    // zero line
    const y0 = pad.t + h - ((0 - ymin) / (ymax - ymin)) * h;
    ctx.strokeStyle = "rgba(18,35,46,0.25)";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(pad.l, y0);
    ctx.lineTo(pad.l + w, y0);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = "#6b8290";
    ctx.font = "12px Manrope, sans-serif";
    ctx.textAlign = "right";
    ctx.fillText(`${ymax.toFixed(0)}%`, pad.l - 6, pad.t + 4);
    ctx.fillText(`${ymin.toFixed(0)}%`, pad.l - 6, pad.t + h);
    ctx.fillText("0%", pad.l - 6, y0 + 4);
    ctx.textAlign = "left";

    plotted.forEach((p, idx) => {
      const color = palette[idx % palette.length];
      const n = Math.max(p.dates.length - 1, 1);

      const plot = (arr, dashed) => {
        if (!arr.length) return;
        ctx.beginPath();
        ctx.strokeStyle = color;
        ctx.lineWidth = dashed ? 1.25 : 2.25;
        ctx.setLineDash(dashed ? [5, 4] : []);
        arr.forEach((v, i) => {
          const x = pad.l + (w * i) / n;
          const y = pad.t + h - ((v - ymin) / (ymax - ymin)) * h;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.setLineDash([]);
      };
      plot(p.strategy, false);
      plot(p.buyHold, true);

      ctx.fillStyle = color;
      ctx.fillText(p.r.ticker, pad.l + 8 + idx * 70, pad.t + 14);
    });

    const first = plotted[0].dates[0];
    const last = plotted[0].dates.at(-1);
    ctx.fillStyle = "#6b8290";
    ctx.fillText(String(first || ""), pad.l, cssH - 12);
    ctx.fillText(String(last || ""), pad.l + w - 70, cssH - 12);

    equityNote.textContent =
      "纵轴 = 累计收益率（%）。实线 = 决策树策略；虚线 = 同标的买入持有。起点均为 0%。";
  }

  toggles.innerHTML = withEquity
    .map((r) => {
      const checked = selected.has(r.ticker) ? "checked" : "";
      return `<label class="chip"><input type="checkbox" data-ticker="${r.ticker}" ${checked}/> ${r.ticker}</label>`;
    })
    .join("");

  toggles.querySelectorAll("input[type=checkbox]").forEach((el) => {
    el.addEventListener("change", () => {
      const t = el.getAttribute("data-ticker");
      if (el.checked) selected.add(t);
      else selected.delete(t);
      drawMultiEquity();
    });
  });

  drawMultiEquity();
  window.addEventListener("resize", drawMultiEquity);

  // Idea vs SPY comparison table
  if (compareWrap) {
    compareWrap.innerHTML = `
      <table class="scan">
        <thead>
          <tr>
            <th>策略标的</th>
            <th>夏普 Sharpe</th>
            <th>策略 CAGR</th>
            <th>策略 Max DD</th>
            <th>CAGR − SPY</th>
            <th>Max DD − SPY</th>
            <th>Sharpe − SPY</th>
          </tr>
        </thead>
        <tbody>
          ${D.results
            .map((r) => {
              const bt = r.backtest || {};
              const vs = r.vs_spy || {};
              const cagrCls = (vs.cagr_diff ?? 0) >= 0 ? "buy" : "sell";
              // Higher (less negative) max DD is better → positive diff is better
              const ddCls = (vs.max_drawdown_diff ?? 0) >= 0 ? "buy" : "sell";
              const shCls = (vs.sharpe_diff ?? 0) >= 0 ? "buy" : "sell";
              const shDiff =
                vs.sharpe_diff == null
                  ? "—"
                  : `${vs.sharpe_diff >= 0 ? "+" : ""}${num(vs.sharpe_diff)}`;
              return `<tr>
                <td><strong>${r.ticker}</strong><div class="mono">${r.signal_label_zh}</div></td>
                <td class="mono">${num(bt.sharpe ?? 0)}</td>
                <td>${pct(bt.cagr ?? 0)}</td>
                <td>${pct(bt.max_drawdown ?? 0)}</td>
                <td class="${cagrCls}">${pctSigned(vs.cagr_diff ?? 0)}</td>
                <td class="${ddCls}">${pctSigned(vs.max_drawdown_diff ?? 0)}</td>
                <td class="${shCls} mono">${shDiff}</td>
              </tr>`;
            })
            .join("")}
        </tbody>
      </table>
      ${
        spy
          ? `<p class="note">差值 = 策略 − SPY买入持有。CAGR/夏普为正更好；Max DD 差值为正表示回撤浅于 SPY。</p>`
          : ""
      }
    `;
  }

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
        <td class="mono">${num(bt.sharpe ?? 0)}<div>CAGR ${pct(bt.cagr ?? 0)}</div></td>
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

  hint.textContent =
    "说明：图表为累计收益率（%）。对比表把每个决策树策略的 CAGR / Max DD / Sharpe 与 SPY 买入持有对照。";
})();
