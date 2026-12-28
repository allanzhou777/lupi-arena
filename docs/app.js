let DATA = null;
let currentArena = "overall";
let currentSort = "elo";

function winRateColor(wr) {
  const clamped = Math.max(15, Math.min(85, wr));
  const t = (clamped - 15) / 70;
  const r = Math.round(239 * (1 - t) + 16 * t);
  const g = Math.round(68 * (1 - t) + 185 * t);
  const b = Math.round(68 * (1 - t) + 129 * t);
  return `rgb(${r}, ${g}, ${b})`;
}

function getArenaObj(key) {
  if (key === "overall") return DATA.overall;
  if (key === "grand_melee") return DATA.grand_melee;
  return DATA.arenas[key];
}

function renderKPIs() {
  const modelCount = Object.keys(DATA.models).length;
  const totalMatches = DATA.overall.total_matches + DATA.grand_melee.total_matches;
  const arenaCount = Object.keys(DATA.arenas).length + 1;
  document.getElementById("kpi-grid").innerHTML = `
    <div class="kpi-box"><div class="kpi-val">${modelCount}</div><div class="kpi-label">Validated Models</div></div>
    <div class="kpi-box"><div class="kpi-val">${totalMatches.toLocaleString()}</div><div class="kpi-label">Matches Simulated</div></div>
    <div class="kpi-box"><div class="kpi-val">${arenaCount}</div><div class="kpi-label">Integer Arenas</div></div>
  `;
  document.getElementById("footer-meta").textContent =
    `${DATA.rules_summary} · Updated ${DATA.generated_at}`;
}

function renderTabs() {
  const tabs = [
    { id: "overall", label: "Overall" },
    ...Object.values(DATA.arenas).map((a) => ({ id: a.arena_id, label: a.title })),
    { id: "grand_melee", label: DATA.grand_melee.title },
  ];
  const el = document.getElementById("arena-tabs");
  el.innerHTML = tabs
    .map(
      (t) =>
        `<button class="tab-btn ${t.id === currentArena ? "active" : ""}" data-arena="${t.id}">${t.label}</button>`
    )
    .join("");
  el.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      currentArena = btn.dataset.arena;
      renderTabs();
      renderArena();
    });
  });
}

function renderArena() {
  const arena = getArenaObj(currentArena);
  document.getElementById("arena-title").textContent = arena.title;
  document.getElementById("arena-subtitle").textContent = arena.subtitle;
  document.getElementById("arena-matches").textContent = `${arena.total_matches.toLocaleString()} matches`;

  const sortToggle = document.getElementById("sort-toggle");
  const heatmapSection = document.getElementById("heatmap-section");
  const head = document.getElementById("leaderboard-head");
  const body = document.getElementById("leaderboard-body");

  if (currentArena === "grand_melee") {
    sortToggle.style.display = "none";
    heatmapSection.style.display = "none";
    head.innerHTML = `
      <tr>
        <th>#</th>
        <th>Model</th>
        <th>Avg Rank</th>
        <th>1st Place %</th>
        <th>Avg Score</th>
        <th>Median Score</th>
        <th>LOC</th>
      </tr>
    `;
    body.innerHTML = arena.leaderboard
      .map((row, idx) => {
        const meta = DATA.models[row.id];
        return `
          <tr data-model="${row.id}">
            <td class="rank-cell rank-${idx + 1}">${idx + 1}</td>
            <td>
              <div class="model-cell">
                <div class="model-name-row">
                  <span class="model-title">${meta.display_name}</span>
                  <span class="provider-badge provider-${meta.provider}">${meta.provider}</span>
                </div>
                <span class="strategy-mini">${meta.strategy_tag}</span>
              </div>
            </td>
            <td class="elo-main">${row.avg_rank.toFixed(2)}</td>
            <td class="mono">${row.first_place_rate.toFixed(1)}%</td>
            <td class="mono">${row.mean_pts.toFixed(1)}</td>
            <td class="mono">${row.median_pts.toFixed(1)}</td>
            <td class="mono">${meta.lines}</td>
          </tr>
        `;
      })
      .join("");
  } else {
    sortToggle.style.display = "flex";
    heatmapSection.style.display = "block";
    const rows = [...arena.leaderboard];
    if (currentSort === "mean_pts") {
      rows.sort((a, b) => b.mean_pts - a.mean_pts);
    } else {
      rows.sort((a, b) => b.elo - a.elo);
    }

    head.innerHTML = `
      <tr>
        <th>#</th>
        <th>Model</th>
        <th>Elo (95% CI)</th>
        <th>Win %</th>
        <th>W–D–L</th>
        <th>Solo (1vN-1)</th>
        <th>Maj (N-1v1)</th>
        <th>Avg Score</th>
        <th>Med Score</th>
      </tr>
    `;
    body.innerHTML = rows
      .map((row, idx) => {
        const meta = DATA.models[row.id];
        const ciSpan = ((row.elo_hi - row.elo_lo) / 2).toFixed(0);
        const soloTxt = row.solo_win_rate !== null ? `${row.solo_win_rate.toFixed(1)}%` : "—";
        const majTxt = row.maj_win_rate !== null ? `${row.maj_win_rate.toFixed(1)}%` : "—";
        return `
          <tr data-model="${row.id}">
            <td class="rank-cell rank-${idx + 1}">${idx + 1}</td>
            <td>
              <div class="model-cell">
                <div class="model-name-row">
                  <span class="model-title">${meta.display_name}</span>
                  <span class="provider-badge provider-${meta.provider}">${meta.provider}</span>
                </div>
                <span class="strategy-mini">${meta.strategy_tag}</span>
              </div>
            </td>
            <td>
              <div class="elo-main">${row.elo.toFixed(1)}</div>
              <div class="elo-ci">±${ciSpan} (${row.elo_lo.toFixed(0)}–${row.elo_hi.toFixed(0)})</div>
            </td>
            <td>
              <div class="wr-bar-wrap">
                <div class="wr-bar"><div class="wr-fill" style="width:${row.win_rate}%"></div></div>
                <span class="mono">${row.win_rate.toFixed(1)}%</span>
              </div>
            </td>
            <td class="mono">${row.wins}–${row.draws}–${row.losses}</td>
            <td class="mono">${soloTxt}</td>
            <td class="mono">${majTxt}</td>
            <td class="mono">${row.mean_pts.toFixed(1)}</td>
            <td class="mono">${row.median_pts.toFixed(1)}</td>
          </tr>
        `;
      })
      .join("");

    renderHeatmap(arena, rows.map((r) => r.id));
  }

  body.querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", () => openModelModal(tr.dataset.model));
  });
}

function renderHeatmap(arena, order) {
  const pw = arena.pairwise;
  const headerCells = order.map((id) => `<th>${id.replace(/_/g, " ")}</th>`).join("");
  const rowsHtml = order
    .map((a) => {
      const cells = order
        .map((b) => {
          if (a === b) return `<td class="heatmap-cell heatmap-diag">—</td>`;
          const cell = pw[a][b];
          const wr = cell.win_rate;
          const [w, d, l] = cell.wdl;
          return `<td class="heatmap-cell" style="background:${winRateColor(wr)}" title="${a} vs ${b}: ${wr}% (${w}W-${d}D-${l}L)">${wr.toFixed(0)}%</td>`;
        })
        .join("");
      return `<tr><th class="row-head">${a}</th>${cells}</tr>`;
    })
    .join("");
  document.getElementById("heatmap-container").innerHTML = `
    <table class="heatmap-table">
      <thead><tr><th></th>${headerCells}</tr></thead>
      <tbody>${rowsHtml}</tbody>
    </table>
  `;
}

function renderScaling() {
  const el = document.getElementById("scaling-grid");
  el.innerHTML = DATA.low_vs_high
    .map((item) => {
      const cls = item.delta_elo >= 0 ? "delta-pos" : "delta-neg";
      const sign = item.delta_elo >= 0 ? "+" : "";
      return `
        <div class="scaling-card">
          <div class="scaling-top">
            <span class="model-title">${item.family}</span>
            <span class="${cls}">${sign}${item.delta_elo.toFixed(1)} Elo</span>
          </div>
          <div class="scaling-bars">
            <div>Low:  ${item.low_elo.toFixed(1)} Elo · ${item.low_pts.toFixed(1)} pts</div>
            <div>High: ${item.high_elo.toFixed(1)} Elo · ${item.high_pts.toFixed(1)} pts</div>
            <div class="muted">Direct High Win%: ${item.direct_high_win_rate.toFixed(1)}%</div>
          </div>
        </div>
      `;
    })
    .join("");
}

function renderStrategies() {
  const order = DATA.overall.leaderboard.map((r) => r.id);
  const el = document.getElementById("strategy-grid");
  el.innerHTML = order
    .map((id) => {
      const meta = DATA.models[id];
      const overall = DATA.overall.leaderboard.find((r) => r.id === id);
      return `
        <div class="strategy-card" data-model="${id}">
          <div class="model-name-row" style="margin-bottom:4px">
            <h3>${meta.display_name}</h3>
            <span class="provider-badge provider-${meta.provider}">${meta.provider}</span>
          </div>
          <div class="tag">${meta.strategy_tag} · ${meta.lines} LOC · ${overall.elo.toFixed(1)} Elo</div>
          <p>${meta.blurb}</p>
        </div>
      `;
    })
    .join("");
  el.querySelectorAll(".strategy-card").forEach((card) => {
    card.addEventListener("click", () => openModelModal(card.dataset.model));
  });
}

function openModelModal(id) {
  const meta = DATA.models[id];
  const overall = DATA.overall.leaderboard.find((r) => r.id === id);
  const melee = DATA.grand_melee.leaderboard.find((r) => r.id === id);
  const arenaCards = Object.values(DATA.arenas)
    .map((a) => {
      const r = a.leaderboard.find((x) => x.id === id);
      return `
        <div class="modal-stat">
          <div class="k">${a.title}</div>
          <div class="v">${r.elo.toFixed(1)} Elo</div>
          <div class="elo-ci">${r.win_rate.toFixed(1)}% · ${r.mean_pts.toFixed(1)} pts</div>
        </div>
      `;
    })
    .join("");

  const pw = DATA.overall.pairwise[id];
  const opps = Object.keys(pw)
    .filter((k) => k !== id)
    .map((k) => ({ opp: k, wr: pw[k].win_rate }))
    .sort((a, b) => b.wr - a.wr);

  document.getElementById("modal-content").innerHTML = `
    <div class="model-name-row" style="margin-bottom:6px">
      <h2 style="margin:0">${meta.display_name}</h2>
      <span class="provider-badge provider-${meta.provider}">${meta.provider}</span>
      <span class="pill">${meta.effort}</span>
    </div>
    <p class="muted" style="margin-bottom:10px">${meta.strategy_tag} · <code>${meta.file}</code> (${meta.lines} lines, hash <code>${meta.code_hash}</code>)</p>
    <p style="margin:0 0 14px">${meta.blurb}</p>
    <div class="modal-grid">
      <div class="modal-stat"><div class="k">Overall Elo</div><div class="v">${overall.elo.toFixed(1)}</div><div class="elo-ci">${overall.elo_lo}–${overall.elo_hi}</div></div>
      <div class="modal-stat"><div class="k">Overall Win %</div><div class="v">${overall.win_rate.toFixed(1)}%</div><div class="elo-ci">${overall.wins}W–${overall.draws}D–${overall.losses}L</div></div>
      <div class="modal-stat"><div class="k">Grand Melee</div><div class="v">#${melee.avg_rank.toFixed(2)}</div><div class="elo-ci">${melee.first_place_rate}% 1st place</div></div>
      ${arenaCards}
    </div>
    <p class="muted">
      <strong>Best matchup:</strong> ${opps[0].opp} (${opps[0].wr.toFixed(1)}%) &nbsp;|&nbsp;
      <strong>Toughest matchup:</strong> ${opps[opps.length - 1].opp} (${opps[opps.length - 1].wr.toFixed(1)}%)
    </p>
  `;
  document.getElementById("model-modal").classList.remove("hidden");
}

document.getElementById("modal-close").addEventListener("click", () => {
  document.getElementById("model-modal").classList.add("hidden");
});
document.getElementById("model-modal").addEventListener("click", (e) => {
  if (e.target.id === "model-modal") {
    document.getElementById("model-modal").classList.add("hidden");
  }
});

document.querySelectorAll(".toggle-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    currentSort = btn.dataset.sort;
    document.querySelectorAll(".toggle-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    renderArena();
  });
});

fetch("data.json")
  .then((r) => r.json())
  .then((json) => {
    DATA = json;
    renderKPIs();
    renderTabs();
    renderArena();
    renderScaling();
    renderStrategies();
  })
  .catch((err) => {
    document.getElementById("arena-subtitle").textContent =
      `Failed to load data.json (${err}). Serve docs/ over HTTP (e.g. python3 -m http.server -d docs) or GitHub Pages.`;
  });
