(() => {
  const money = (n) => {
    const v = Number(n);
    if (!Number.isFinite(v)) return "—";
    return v.toLocaleString(undefined, {
      style: "currency",
      currency: "USD",
      maximumFractionDigits: 2,
    });
  };

  const pct = (n) => {
    const v = Number(n);
    if (!Number.isFinite(v)) return "—";
    return `${(v * 100).toFixed(2)}%`;
  };

  const el = (id) => document.getElementById(id);

  function chip(text, tone) {
    const span = document.createElement("span");
    span.className = "chip" + (tone ? ` ${tone}` : "");
    span.textContent = text;
    return span;
  }

  function renderStats(account, clock) {
    const items = [
      ["Equity", money(account.equity)],
      ["Cash", money(account.cash)],
      ["Buying power", money(account.buying_power)],
      ["Portfolio value", money(account.portfolio_value)],
      ["Long market value", money(account.long_market_value)],
      ["Account", account.account_number || "—"],
    ];
    el("stats").innerHTML = items
      .map(
        ([label, value]) => `
        <div class="stat-card">
          <div class="label">${label}</div>
          <div class="value">${value}</div>
        </div>`
      )
      .join("");

    const row = el("status-row");
    row.innerHTML = "";
    row.appendChild(
      chip(
        account.status === "ACTIVE" ? "ACTIVE" : String(account.status || "unknown"),
        account.status === "ACTIVE" ? "good" : "warn"
      )
    );
    row.appendChild(
      chip(
        clock?.is_open ? "Market open" : "Market closed",
        clock?.is_open ? "good" : "warn"
      )
    );
    if (clock?.next_open) {
      row.appendChild(chip(`Next open ${clock.next_open}`));
    }
  }

  function tableOrEmpty(container, headers, rows) {
    if (!rows.length) {
      container.innerHTML = `<p class="empty">None</p>`;
      return;
    }
    const head = headers.map((h) => `<th>${h}</th>`).join("");
    const body = rows
      .map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`)
      .join("");
    container.innerHTML = `<table class="data"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
  }

  function renderPositions(positions) {
    tableOrEmpty(
      el("positions"),
      ["Symbol", "Qty", "Avg entry", "Market value", "Unrealized P/L"],
      (positions || []).map((p) => [
        p.symbol,
        p.qty,
        money(p.avg_entry_price),
        money(p.market_value),
        `${money(p.unrealized_pl)} (${pct(p.unrealized_plpc)})`,
      ])
    );
  }

  function renderOrders(containerId, orders) {
    tableOrEmpty(
      el(containerId),
      ["Side", "Qty", "Symbol", "Type", "TIF", "Status", "Submitted"],
      (orders || []).map((o) => [
        o.side,
        o.filled_qty && Number(o.filled_qty) > 0
          ? `${o.filled_qty}/${o.qty}`
          : o.qty,
        o.symbol,
        o.type,
        o.time_in_force,
        o.status,
        `<span class="mono">${o.submitted_at || "—"}</span>`,
      ])
    );
  }

  async function load() {
    const err = el("error");
    err.hidden = true;
    try {
      const res = await fetch("/api/account", { cache: "no-store" });
      const data = await res.json();
      if (!res.ok || !data.ok) {
        throw new Error(data.error || `HTTP ${res.status}`);
      }
      renderStats(data.account, data.clock);
      renderPositions(data.positions);
      renderOrders("open-orders", data.open_orders);
      renderOrders("closed-orders", data.closed_orders);
      el("updated").textContent = `Updated ${new Date().toLocaleString()}`;
    } catch (e) {
      err.hidden = false;
      err.textContent =
        e.message ||
        "Could not load account. Run python paper_dashboard.py with ALPACA_API_KEY / ALPACA_API_SECRET set.";
    }
  }

  el("refresh-btn").addEventListener("click", load);
  load();
  setInterval(load, 30000);
})();
