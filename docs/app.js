let DATA = null;
let currentArena = "melee_10p_100";
let currentSort = "elo";
let currentReplay = null;
let currentRound = 1;
let playTimer = null;

const MODEL_COLORS = {
  opus_5_6_high: { color: "#c85a32", dash: "" },
  opus_5_6_low: { color: "#e89b7c", dash: "5,3" },
  sonnet_5_6_high: { color: "#d97757", dash: "" },
  sonnet_5_6_low: { color: "#f0b49c", dash: "5,3" },
  astra_high: { color: "#10a37f", dash: "" },
  astra_low: { color: "#5ec9ad", dash: "5,3" },
  neon_high: { color: "#2563eb", dash: "" },
  neon_low: { color: "#7aa7f9", dash: "5,3" },
  helium_high: { color: "#4f46e5", dash: "" },
  helium_low: { color: "#9390f5", dash: "5,3" },
};

function getModelColor(id) {
  if (MODEL_COLORS[id]) return MODEL_COLORS[id];
  return { color: "#4b5563", dash: "" };
}

function getArenaObj(key) {
  if (key === "overall") return DATA.overall;
  return DATA.arenas[key];
}

function matrixCellStyle(wr) {
  const diff = wr - 50;
  if (Math.abs(diff) < 1.5) {
    return "background:#f3f4f6;color:#374151;";
  }
  const intensity = Math.min(1, Math.abs(diff) / 42);
  const alpha = (0.14 + 0.44 * intensity).toFixed(2);
  if (diff > 0) {
    return `background:rgba(22, 163, 74, ${alpha});color:#052e16;`;
  }
  return `background:rgba(220, 38, 38, ${alpha});color:#450a0a;`;
}

function renderMeta() {
  const nModels = Object.keys(DATA.models).length;
  const nMatches = DATA.overall.total_matches;
  const nArenas = Object.keys(DATA.arenas).length;
  document.getElementById("meta-line").textContent =
    `${nModels} models · ${nMatches.toLocaleString()} matches · ${nArenas} integer arenas · updated ${DATA.generated_at}`;
  document.getElementById("footer-meta").textContent =
    `${DATA.rules_summary} · ${DATA.generated_at}`;
}

function renderTabs() {
  const tabs = [
    ...Object.values(DATA.arenas).map((a) => ({ id: a.arena_id, label: a.title })),
    { id: "overall", label: "Overall" },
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
  document.getElementById("arena-subtitle").textContent =
    `${arena.subtitle} (${arena.total_matches.toLocaleString()} matches)`;

  const head = document.getElementById("leaderboard-head");
  const body = document.getElementById("leaderboard-body");
  const rows = [...arena.leaderboard];
  if (currentSort === "mean_pts") {
    rows.sort((a, b) => b.mean_pts - a.mean_pts);
  } else {
    rows.sort((a, b) => b.elo - a.elo);
  }

  const isMelee = Boolean(arena.is_melee);
  head.innerHTML = isMelee
    ? `
      <tr>
        <th class="center">#</th>
        <th>Model</th>
        <th class="num">Elo (95% CI)</th>
        <th class="num">Avg Rank</th>
        <th class="num">1st Place %</th>
        <th class="num">Pairwise Win %</th>
        <th class="num">Avg Score</th>
        <th class="num">Median</th>
      </tr>
    `
    : `
      <tr>
        <th class="center">#</th>
        <th>Model</th>
        <th class="num">Elo (95% CI)</th>
        <th class="num">Win %</th>
        <th class="num">W–D–L</th>
        <th class="num">Avg Score</th>
        <th class="num">Median</th>
      </tr>
    `;

  body.innerHTML = rows
    .map((row, idx) => {
      const meta = DATA.models[row.id];
      const ciHalf = ((row.elo_hi - row.elo_lo) / 2).toFixed(0);
      const mc = getModelColor(row.id).color;
      const dot = `<span class="brand-dot" style="background:${mc}"></span>`;
      if (isMelee) {
        return `
          <tr class="row-${meta.provider}">
            <td class="center">${idx + 1}</td>
            <td>
              <div class="model-name">${dot}${meta.display_name}</div>
              <div class="model-sub">${meta.provider} · ${meta.strategy_tag}</div>
            </td>
            <td class="num">
              <strong>${row.elo.toFixed(1)}</strong>
              <span class="ci">±${ciHalf}</span>
            </td>
            <td class="num">${row.avg_rank.toFixed(2)}</td>
            <td class="num">${row.first_place_rate.toFixed(1)}%</td>
            <td class="num">${row.win_rate.toFixed(1)}%</td>
            <td class="num">${row.mean_pts.toFixed(1)}</td>
            <td class="num">${row.median_pts.toFixed(1)}</td>
          </tr>
        `;
      }
      return `
        <tr class="row-${meta.provider}">
          <td class="center">${idx + 1}</td>
          <td>
            <div class="model-name">${dot}${meta.display_name}</div>
            <div class="model-sub">${meta.provider} · ${meta.strategy_tag}</div>
          </td>
          <td class="num">
            <strong>${row.elo.toFixed(1)}</strong>
            <span class="ci">±${ciHalf}</span>
          </td>
          <td class="num">${row.win_rate.toFixed(1)}%</td>
          <td class="num">${row.wins}–${row.draws}–${row.losses}</td>
          <td class="num">${row.mean_pts.toFixed(1)}</td>
          <td class="num">${row.median_pts.toFixed(1)}</td>
        </tr>
      `;
    })
    .join("");

  renderHeatmap(arena, rows.map((r) => r.id));
}

function renderHeatmap(arena, order) {
  const pw = arena.pairwise;
  const headerCells = order.map((id) => `<th>${id}</th>`).join("");
  const rowsHtml = order
    .map((a) => {
      const cells = order
        .map((b) => {
          if (a === b) return `<td style="background:#f9fafb;color:#9ca3af">—</td>`;
          const cell = pw[a][b];
          const wr = cell.win_rate;
          const [w, d, l] = cell.wdl;
          return `<td class="heatmap-cell" style="${matrixCellStyle(wr)}" title="Row (Winner) ${a} vs Col (Loser) ${b}: ${wr}% (${w}W-${d}D-${l}L)">${wr.toFixed(0)}%</td>`;
        })
        .join("");
      return `<tr><th class="row-head">${a}</th>${cells}</tr>`;
    })
    .join("");
  document.getElementById("heatmap-container").innerHTML = `
    <table class="heatmap-table">
      <thead><tr><th class="corner-head">Winner ↓ / Loser →</th>${headerCells}</tr></thead>
      <tbody>${rowsHtml}</tbody>
    </table>
  `;
}

function renderModelsTable() {
  const order = DATA.overall.leaderboard.map((r) => r.id);
  document.getElementById("models-body").innerHTML = order
    .map((id) => {
      const meta = DATA.models[id];
      const overall = DATA.overall.leaderboard.find((r) => r.id === id);
      const mc = getModelColor(id).color;
      return `
        <tr class="row-${meta.provider} strat-row-${meta.provider}">
          <td><span class="model-name"><span class="brand-dot" style="background:${mc}"></span>${meta.display_name}</span></td>
          <td>${meta.provider}</td>
          <td class="num">${meta.lines}</td>
          <td class="num"><strong>${overall.elo.toFixed(1)}</strong></td>
          <td>
            <div class="strat-tag strat-tag-${meta.provider}">${meta.strategy_tag}</div>
            <div>${meta.blurb}</div>
          </td>
        </tr>
      `;
    })
    .join("");
}

function initReplays() {
  const sel = document.getElementById("replay-select");
  sel.innerHTML = DATA.replays
    .map((r, i) => `<option value="${i}">${r.title}</option>`)
    .join("");
  sel.addEventListener("change", () => {
    stopPlay();
    loadReplay(Number(sel.value));
  });
  document.getElementById("round-slider").addEventListener("input", (e) => {
    stopPlay();
    currentRound = Number(e.target.value);
    renderReplayFrame();
  });
  document.getElementById("btn-play").addEventListener("click", () => {
    if (playTimer) stopPlay();
    else startPlay();
  });
  document.getElementById("btn-step").addEventListener("click", () => {
    stopPlay();
    if (currentRound < currentReplay.num_rounds) {
      currentRound += 1;
      renderReplayFrame();
    }
  });
  document.getElementById("btn-reset").addEventListener("click", () => {
    stopPlay();
    currentRound = 1;
    renderReplayFrame();
  });

  if (DATA.replays.length > 0) {
    loadReplay(0);
  }
}

function loadReplay(index) {
  currentReplay = DATA.replays[index];
  currentRound = currentReplay.num_rounds;
  const slider = document.getElementById("round-slider");
  slider.min = "1";
  slider.max = String(currentReplay.num_rounds);
  slider.value = String(currentRound);
  document.getElementById("replay-subtitle").textContent = currentReplay.subtitle;
  renderReplayFrame();
}

function startPlay() {
  if (currentRound >= currentReplay.num_rounds) {
    currentRound = 1;
  }
  document.getElementById("btn-play").textContent = "Pause";
  playTimer = setInterval(() => {
    if (currentRound >= currentReplay.num_rounds) {
      stopPlay();
      return;
    }
    currentRound += 1;
    renderReplayFrame();
  }, 110);
}

function stopPlay() {
  if (playTimer) {
    clearInterval(playTimer);
    playTimer = null;
  }
  document.getElementById("btn-play").textContent = "Play";
}

function renderReplayFrame() {
  const rep = currentReplay;
  const rnd = rep.rounds[currentRound - 1];
  document.getElementById("round-slider").value = String(currentRound);
  document.getElementById("round-label").textContent = `Round ${currentRound} / ${rep.num_rounds}`;

  const W = 840;
  const H = 290;
  const padL = 56;
  const padR = 20;
  const padT = 16;
  const padB = 30;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const lastRound = rep.rounds[rep.num_rounds - 1];
  const maxScore = Math.max(
    1,
    ...rep.seats.map((s) => Number(lastRound.scores[String(s.pid)] || 0))
  );

  const xOf = (r) => padL + ((r - 1) / Math.max(1, rep.num_rounds - 1)) * plotW;
  const yOf = (sc) => padT + plotH - (sc / maxScore) * plotH;

  let svg = "";
  for (const t of [0, 0.25, 0.5, 0.75, 1.0]) {
    const val = Math.round(maxScore * t);
    const y = yOf(val);
    svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#e5e7eb" stroke-width="1" />`;
    svg += `<text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="#6b7280" font-family="monospace">${val}</text>`;
  }

  const curX = xOf(currentRound);
  svg += `<line x1="${curX}" y1="${padT}" x2="${curX}" y2="${padT + plotH}" stroke="#9ca3af" stroke-dasharray="3,3" stroke-width="1" />`;

  rep.seats.forEach((seat) => {
    const style = getModelColor(seat.family);
    const pidKey = String(seat.pid);
    const pts = [];
    for (let i = 0; i < currentRound; i++) {
      const rObj = rep.rounds[i];
      pts.push(`${xOf(rObj.r).toFixed(1)},${yOf(rObj.scores[pidKey]).toFixed(1)}`);
    }
    const dashAttr = style.dash ? ` stroke-dasharray="${style.dash}"` : "";
    svg += `<polyline fill="none" stroke="${style.color}" stroke-width="2.1"${dashAttr} points="${pts.join(" ")}" />`;
    const curY = yOf(rnd.scores[pidKey]);
    svg += `<circle cx="${curX.toFixed(1)}" cy="${curY.toFixed(1)}" r="3.4" fill="${style.color}" />`;
  });

  svg += `<text x="${padL}" y="${H - 8}" font-size="11" fill="#6b7280" font-family="monospace">Round 1</text>`;
  svg += `<text x="${W - padR}" y="${H - 8}" text-anchor="end" font-size="11" fill="#6b7280" font-family="monospace">Round ${rep.num_rounds}</text>`;
  document.getElementById("score-chart").innerHTML = svg;

  document.getElementById("replay-legend").innerHTML = rep.seats
    .map((seat) => {
      const style = getModelColor(seat.family);
      return `<span class="legend-item"><span class="swatch" style="background:${style.color}"></span>${seat.family}</span>`;
    })
    .join("");

  if (rnd.winner !== null) {
    const winSeat = rep.seats.find((s) => s.pid === rnd.winner);
    document.getElementById("round-summary").innerHTML =
      `<strong>Round ${rnd.r}:</strong> <strong>${winSeat.family}</strong> won <strong>+${rnd.points}</strong> with lowest unique bid <code>${rnd.winning_bid}</code>.`;
  } else {
    document.getElementById("round-summary").innerHTML =
      `<strong>Round ${rnd.r}:</strong> All bids collided — no winner (0 points awarded).`;
  }

  const bidCounts = {};
  for (const seat of rep.seats) {
    const b = rnd.bids[String(seat.pid)];
    bidCounts[b] = (bidCounts[b] || 0) + 1;
  }

  const sortedSeats = [...rep.seats].sort(
    (a, b) => rnd.scores[String(b.pid)] - rnd.scores[String(a.pid)]
  );
  document.getElementById("replay-round-body").innerHTML = sortedSeats
    .map((seat, idx) => {
      const pidKey = String(seat.pid);
      const b = rnd.bids[pidKey];
      const sc = rnd.scores[pidKey];
      const isWin = rnd.winner === seat.pid;
      let outcome = "—";
      if (isWin) outcome = `+${rnd.points}`;
      else if (bidCounts[b] > 1) outcome = "collided";
      const meta = DATA.models[seat.family];
      const mc = getModelColor(seat.family).color;
      return `
        <tr class="row-${meta.provider} ${isWin ? "win-row" : ""}">
          <td class="center">${idx + 1}</td>
          <td><span class="model-name"><span class="brand-dot" style="background:${mc}"></span>${seat.family}</span></td>
          <td class="center">${b}</td>
          <td class="center">${outcome}</td>
          <td class="center"><strong>${sc.toFixed(0)}</strong></td>
        </tr>
      `;
    })
    .join("");
}

document.querySelectorAll(".link-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    currentSort = btn.dataset.sort;
    document.querySelectorAll(".link-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    renderArena();
  });
});

fetch("data.json")
  .then((r) => r.json())
  .then((json) => {
    DATA = json;
    if (!DATA.arenas[currentArena]) {
      currentArena = "overall";
    }
    renderMeta();
    renderTabs();
    renderArena();
    renderModelsTable();
    initReplays();
  })
  .catch((err) => {
    document.getElementById("arena-subtitle").textContent =
      `Failed to load data.json (${err}). Serve docs/ via HTTP (python3 -m http.server -d docs 8000) or GitHub Pages.`;
  });
