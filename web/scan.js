(() => {
  const D = window.SCAN_DATA;
  const money = (n) =>
    Number(n).toLocaleString(undefined, {
      style: "currency",
      currency: "USD",
      maximumFractionDigits: 2,
    });
  const pct = (x) => `${(Number(x) * 100).toFixed(1)}%`;

  const chips = document.getElementById("chips");
  const meta = document.getElementById("meta");
  const wrap = document.getElementById("table-wrap");
  const hint = document.getElementById("hint");

  if (!D || !Array.isArray(D.results)) {
    meta.textContent =
      "还没有扫描结果。请先在项目根目录运行：python scan.py ，然后刷新本页。";
    hint.textContent =
      "命令示例：python scan.py    或    python scan.py --buys-only";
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
    `建议买入股数 ${D.shares}`;

  const rows = D.results
    .map((r) => {
      const cls = r.signal_label === "buy" ? "buy" : r.signal_label === "sell" ? "sell" : "";
      const buyP = r.probabilities?.buy != null ? pct(r.probabilities.buy) : "—";
      const sellP = r.probabilities?.sell != null ? pct(r.probabilities.sell) : "—";
      const holdP = r.probabilities?.hold != null ? pct(r.probabilities.hold) : "—";
      return `<tr class="${cls}">
        <td><strong>${r.ticker}</strong><div class="mono">${r.as_of}</div></td>
        <td>${r.signal_label_zh}<div class="mono">${r.signal_label}</div></td>
        <td>${money(r.close)}</td>
        <td>买 ${buyP}<br/>持 ${holdP}<br/>卖 ${sellP}</td>
        <td>${r.target_position}</td>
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
          <th>目标仓位</th>
          <th>建议股数 / 金额</th>
          <th>样本外准确率</th>
        </tr>
      </thead>
      <tbody>${rows || `<tr><td colspan="7">没有结果</td></tr>`}</tbody>
    </table>
  `;

  hint.textContent =
    "说明：每只股票用自己的 Alpaca 历史单独训练一棵树。若要真正动用纸上资金，请对买入标的运行 paper_trade.py --ticker 代码。";
})();
