let DATA = null;
let currentArena = "overall";
let currentSort = "elo";
let currentFilter = "all";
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
  baseline_uniform: { color: "#6b7280", dash: "2,2" },
  ref_low_random: { color: "#9ca3af", dash: "2,2" },
  ref_log_uniform: { color: "#4b5563", dash: "6,3" },
  ref_poisson_prior: { color: "#374151", dash: "6,3" },
  ref_prev_win_jitter: { color: "#78716c", dash: "4,3" },
  ref_prev_resample: { color: "#a8a29e", dash: "4,3" },
  ref_collision_avoider: { color: "#52525b", dash: "3,2" },
  ref_empirical_br: { color: "#1f2937", dash: "5,2" },
};

const CLONE_DASHES = ["", "6,3", "2,2", "8,3,2,3", "4,4"];

function getModelColor(id) {
  if (MODEL_COLORS[id]) return MODEL_COLORS[id];
  return { color: "#6b7280", dash: "3,3" };
}

function getArenaObj(key) {
  if (key === "overall") return DATA.overall;
  return DATA.arenas[key];
}

function formatDelta(val) {
  const sign = val > 0 ? "+" : "";
  const cls = val >= 15 ? "delta-pos" : val <= -15 ? "delta-neg" : "delta-flat";
  return `<span class="${cls}">${sign}${val.toFixed(1)}</span>`;
}

function refBadge(meta) {
  if (!meta.is_reference) return "";
  return `<span class="ref-badge">REF</span>`;
}

function renderMeta() {
  const nLlm = DATA.overall.llm_count || Object.values(DATA.models).filter((m) => !m.is_reference).length;
  const nRef = DATA.overall.reference_count || Object.values(DATA.models).filter((m) => m.is_reference).length;
  const nMatches = DATA.overall.total_matches;
  const nArenas = Object.keys(DATA.arenas).length;
  const forfeits = DATA.overall.forfeits || 0;
  document.getElementById("meta-line").textContent =
    `${nLlm} LLMs + ${nRef} reference bots · ${nMatches.toLocaleString()} matches · ${nArenas} arenas · ${forfeits} forfeits · updated ${DATA.generated_at}`;
  document.getElementById("footer-meta").textContent =
    `${DATA.rules_summary} · ${DATA.generated_at}`;
  document.getElementById("filter-all").textContent = `All (${nLlm + nRef})`;
  document.getElementById("filter-llm").textContent = `LLMs (${nLlm})`;
  document.getElementById("filter-ref").textContent = `Reference (${nRef})`;
}

function renderTabs() {
  const tabs = [
    { id: "overall", label: "Overall" },
    ...Object.values(DATA.arenas).map((a) => ({ id: a.arena_id, label: a.title })),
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

function filterRows(rows) {
  if (currentFilter === "llm") {
    return rows.filter((r) => !DATA.models[r.id].is_reference);
  }
  if (currentFilter === "ref") {
    return rows.filter((r) => DATA.models[r.id].is_reference);
  }
  return rows;
}

function renderArena() {
  const arena = getArenaObj(currentArena);
  document.getElementById("arena-subtitle").textContent =
    `${arena.subtitle} (${arena.total_matches.toLocaleString()} matches)`;

  const head = document.getElementById("leaderboard-head");
  const body = document.getElementById("leaderboard-body");
  let rows = filterRows([...arena.leaderboard]);
  if (currentSort === "mean_pts") {
    rows.sort((a, b) => b.mean_pts - a.mean_pts);
  } else {
    rows.sort((a, b) => b.elo - a.elo);
  }

  const isOverall = Boolean(arena.is_overall);
  const isMelee = Boolean(arena.is_melee);
  const hasSplits = !isOverall && !isMelee && rows.some((r) => r.split_win_rates);

  if (isOverall) {
    const arenaCols = arena.arena_order
      .map((a) => `<th class="num">${a.short_title}</th>`)
      .join("");
    head.innerHTML = `
      <tr>
        <th class="center">#</th>
        <th>Bot</th>
        <th class="num">Overall Elo (95% CI)</th>
        <th class="num" title="Average of each arena's opponent-beat percentage">Avg Beat %</th>
        ${arenaCols}
        <th class="num">Avg Score</th>
      </tr>
    `;
  } else if (isMelee) {
    head.innerHTML = `
      <tr>
        <th class="center">#</th>
        <th>Bot</th>
        <th class="num">Elo (95% CI)</th>
        <th class="num">Avg Rank</th>
        <th class="num">1st Place %</th>
        <th class="num" title="% of table opponents outscored in each multi-player match">Beat %</th>
        <th class="num">Avg Score</th>
        <th class="num">Median</th>
      </tr>
    `;
  } else if (hasSplits) {
    head.innerHTML = `
      <tr>
        <th class="center">#</th>
        <th>Bot</th>
        <th class="num">Elo (95% CI)</th>
        <th class="num">Win %</th>
        <th class="num">W–D–L</th>
        <th class="num" title="Solo 1 seat vs 4 clones">1v4</th>
        <th class="num" title="Minority 2 seats vs 3 clones">2v3</th>
        <th class="num" title="Majority 3 seats vs 2 clones">3v2</th>
        <th class="num" title="Supermajority 4 seats vs 1 solo">4v1</th>
        <th class="num">Avg Score</th>
      </tr>
    `;
  } else {
    head.innerHTML = `
      <tr>
        <th class="center">#</th>
        <th>Bot</th>
        <th class="num">Elo (95% CI)</th>
        <th class="num">Win %</th>
        <th class="num">W–D–L</th>
        <th class="num">Avg Score</th>
        <th class="num">Median</th>
      </tr>
    `;
  }

  body.innerHTML = rows
    .map((row, idx) => {
      const meta = DATA.models[row.id];
      const ciHalf = ((row.elo_hi - row.elo_lo) / 2).toFixed(0);
      const mc = getModelColor(row.id).color;
      const dot = `<span class="brand-dot" style="background:${mc}"></span>`;
      const rowCls = meta.is_reference ? "row-Reference" : `row-${meta.provider}`;

      if (isOverall) {
        const subElos = arena.arena_order
          .map((a) => `<td class="num muted-num">${row.arena_elos[a.id].toFixed(0)}</td>`)
          .join("");
        return `
          <tr class="${rowCls}">
            <td class="center">${idx + 1}</td>
            <td>
              <div class="model-name">${dot}${meta.display_name}${refBadge(meta)}</div>
              <div class="model-sub">${meta.provider} · ${meta.strategy_tag}</div>
            </td>
            <td class="num">
              <strong>${row.elo.toFixed(1)}</strong>
              <span class="ci">±${ciHalf}</span>
            </td>
            <td class="num">${row.win_rate.toFixed(1)}%</td>
            ${subElos}
            <td class="num">${row.mean_pts.toFixed(1)}</td>
          </tr>
        `;
      }

      if (isMelee) {
        return `
          <tr class="${rowCls}">
            <td class="center">${idx + 1}</td>
            <td>
              <div class="model-name">${dot}${meta.display_name}${refBadge(meta)}</div>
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

      if (hasSplits) {
        const sp = row.split_win_rates || {};
        const fmtSplit = (k) => (sp[k] !== undefined ? `${sp[k].toFixed(0)}%` : "—");
        return `
          <tr class="${rowCls}">
            <td class="center">${idx + 1}</td>
            <td>
              <div class="model-name">${dot}${meta.display_name}${refBadge(meta)}</div>
              <div class="model-sub">${meta.provider} · ${meta.strategy_tag}</div>
            </td>
            <td class="num">
              <strong>${row.elo.toFixed(1)}</strong>
              <span class="ci">±${ciHalf}</span>
            </td>
            <td class="num">${row.win_rate.toFixed(1)}%</td>
            <td class="num">${row.wins}–${row.draws}–${row.losses}</td>
            <td class="num muted-num">${fmtSplit("1v4")}</td>
            <td class="num muted-num">${fmtSplit("2v3")}</td>
            <td class="num muted-num">${fmtSplit("3v2")}</td>
            <td class="num muted-num">${fmtSplit("4v1")}</td>
            <td class="num">${row.mean_pts.toFixed(1)}</td>
          </tr>
        `;
      }

      return `
        <tr class="${rowCls}">
          <td class="center">${idx + 1}</td>
          <td>
            <div class="model-name">${dot}${meta.display_name}${refBadge(meta)}</div>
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
}

function renderEffortScaling() {
  const scaling = DATA.effort_scaling || [];
  const arenaOrder = DATA.overall.arena_order || [];
  document.getElementById("scaling-head").innerHTML = `
    <tr>
      <th>Model Family</th>
      <th class="num">Low Elo</th>
      <th class="num">High Elo</th>
      <th class="num">Overall Δ</th>
      ${arenaOrder.map((a) => `<th class="num">${a.short_title} Δ</th>`).join("")}
    </tr>
  `;
  document.getElementById("scaling-body").innerHTML = scaling
    .map((row) => {
      const mc = getModelColor(row.high_id).color;
      const arenaCells = arenaOrder
        .map((a) => `<td class="num">${formatDelta(row.arena_deltas[a.id])}</td>`)
        .join("");
      return `
        <tr class="row-${row.provider}">
          <td>
            <span class="model-name">
              <span class="brand-dot" style="background:${mc}"></span>${row.family_label}
            </span>
          </td>
          <td class="num">${row.low_elo.toFixed(1)}</td>
          <td class="num"><strong>${row.high_elo.toFixed(1)}</strong></td>
          <td class="num"><strong>${formatDelta(row.delta_elo)}</strong></td>
          ${arenaCells}
        </tr>
      `;
    })
    .join("");
}

function renderModelsTable() {
  const order = DATA.overall.leaderboard.map((r) => r.id);
  document.getElementById("models-body").innerHTML = order
    .map((id) => {
      const meta = DATA.models[id];
      const overall = DATA.overall.leaderboard.find((r) => r.id === id);
      const mc = getModelColor(id).color;
      const provClass = meta.is_reference ? "Reference" : meta.provider;
      return `
        <tr class="row-${provClass} strat-row-${provClass}">
          <td><span class="model-name"><span class="brand-dot" style="background:${mc}"></span>${meta.display_name}${refBadge(meta)}</span></td>
          <td>${meta.provider}</td>
          <td class="num">${meta.lines}</td>
          <td class="num"><strong>${overall.elo.toFixed(1)}</strong></td>
          <td>
            <div class="strat-tag strat-tag-${provClass}">${meta.strategy_tag}</div>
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

function getSeatLabel(seat) {
  return seat.label || seat.family;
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

  const familySeen = {};
  rep.seats.forEach((seat) => {
    const style = getModelColor(seat.family);
    const cloneIdx = familySeen[seat.family] || 0;
    familySeen[seat.family] = cloneIdx + 1;
    const dash = cloneIdx > 0 ? CLONE_DASHES[cloneIdx % CLONE_DASHES.length] : style.dash;
    const opacity = cloneIdx > 0 ? Math.max(0.45, 1 - cloneIdx * 0.22) : 1;

    const pidKey = String(seat.pid);
    const pts = [];
    for (let i = 0; i < currentRound; i++) {
      const rObj = rep.rounds[i];
      pts.push(`${xOf(rObj.r).toFixed(1)},${yOf(rObj.scores[pidKey]).toFixed(1)}`);
    }
    const dashAttr = dash ? ` stroke-dasharray="${dash}"` : "";
    svg += `<polyline fill="none" stroke="${style.color}" stroke-opacity="${opacity}" stroke-width="2.1"${dashAttr} points="${pts.join(" ")}" />`;
    const curY = yOf(rnd.scores[pidKey]);
    svg += `<circle cx="${curX.toFixed(1)}" cy="${curY.toFixed(1)}" r="3.4" fill="${style.color}" fill-opacity="${opacity}" />`;
  });

  svg += `<text x="${padL}" y="${H - 8}" font-size="11" fill="#6b7280" font-family="monospace">Round 1</text>`;
  svg += `<text x="${W - padR}" y="${H - 8}" text-anchor="end" font-size="11" fill="#6b7280" font-family="monospace">Round ${rep.num_rounds}</text>`;
  document.getElementById("score-chart").innerHTML = svg;

  document.getElementById("replay-legend").innerHTML = rep.seats
    .map((seat) => {
      const style = getModelColor(seat.family);
      return `<span class="legend-item"><span class="swatch" style="background:${style.color}"></span>${getSeatLabel(seat)}</span>`;
    })
    .join("");

  if (rnd.winner !== null) {
    const winSeat = rep.seats.find((s) => s.pid === rnd.winner);
    document.getElementById("round-summary").innerHTML =
      `<strong>Round ${rnd.r}:</strong> <strong>${getSeatLabel(winSeat)}</strong> won <strong>+${rnd.points}</strong> with lowest unique bid <code>${rnd.winning_bid}</code>.`;
  } else {
    document.getElementById("round-summary").innerHTML =
      `<strong>Round ${rnd.r}:</strong> All bids collided — no winner (0 points awarded).`;
  }

  const bidCounts = {};
  for (const seat of rep.seats) {
    const b = rnd.bids[String(seat.pid)];
    if (b !== null && b !== undefined) {
      bidCounts[b] = (bidCounts[b] || 0) + 1;
    }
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
      const isForfeit = b === null || b === undefined;
      let outcome = "—";
      if (isForfeit) outcome = "forfeit";
      else if (isWin) outcome = `+${rnd.points}`;
      else if (bidCounts[b] > 1) outcome = "collided";
      const meta = DATA.models[seat.family];
      const mc = getModelColor(seat.family).color;
      const rowCls = meta.is_reference ? "row-Reference" : `row-${meta.provider}`;
      return `
        <tr class="${rowCls} ${isWin ? "win-row" : ""}">
          <td class="center">${idx + 1}</td>
          <td><span class="model-name"><span class="brand-dot" style="background:${mc}"></span>${getSeatLabel(seat)}${refBadge(meta)}</span></td>
          <td class="center">${isForfeit ? "—" : b}</td>
          <td class="center">${outcome}</td>
          <td class="center"><strong>${sc.toFixed(0)}</strong></td>
        </tr>
      `;
    })
    .join("");
}

document.querySelectorAll("#sort-toggle .link-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    currentSort = btn.dataset.sort;
    document.querySelectorAll("#sort-toggle .link-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    renderArena();
  });
});

document.querySelectorAll("#filter-toggle .link-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    currentFilter = btn.dataset.filter;
    document.querySelectorAll("#filter-toggle .link-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    renderArena();
  });
});

fetch("data.json")
  .then((r) => r.json())
  .then((json) => {
    DATA = json;
    if (currentArena !== "overall" && !DATA.arenas[currentArena]) {
      currentArena = "overall";
    }
    renderMeta();
    renderTabs();
    renderArena();
    renderEffortScaling();
    renderModelsTable();
    initReplays();
  })
  .catch((err) => {
    document.getElementById("arena-subtitle").textContent =
      `Failed to load data.json (${err}). Serve docs/ via HTTP (python3 -m http.server -d docs 8000) or GitHub Pages.`;
  });
