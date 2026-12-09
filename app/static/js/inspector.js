/** Right-hand inspector panel: Champion Inspector, Complete My Team, and Lobby Draft. */

import { computeTeamFinishers, orientedRelation, store } from './state.js';
import { themeVars } from './renderer.js';

export function renderRoleControls(onRoleChange) {
  const T = themeVars();
  const roles = ['ALL', ...Array.from(new Set(store.nodes.map(n => n.primary_role))).sort()];
  const filtersEl = document.getElementById('roleFilters');
  filtersEl.innerHTML = '';
  roles.forEach(role => {
    const btn = document.createElement('button');
    btn.className = `filter-tab${store.selectedRole === role ? ' active' : ''}`;
    btn.textContent = role === 'ALL' ? 'All Roles' : role;
    btn.onclick = () => {
      store.selectedRole = role;
      renderRoleControls(onRoleChange);
      onRoleChange();
    };
    filtersEl.appendChild(btn);
  });

  const legendEl = document.getElementById('roleLegend');
  legendEl.innerHTML = roles
    .filter(r => r !== 'ALL')
    .map(r => `<span><span class="swatch" style="background:${T.roleColors[r] || T.muted}"></span>${r}</span>`)
    .join('');
}

function renderPartnerList(items, onSelect) {
  if (!items.length) return '<div class="muted" style="font-size:12px;">No pairs above threshold.</div>';
  return `<div class="partner-list">${items
    .map(item => {
      const cls = item.pp >= 0 ? 'pos' : 'neg';
      const star = item.edge.excludes_zero ? '' : ' ·';
      return `<button class="partner-row" data-cid="${item.partner.id}">
        <span>${item.partner.name} <span class="muted" style="font-size:11px;">${item.partner.primary_role}</span></span>
        <span class="mono ${cls}">${item.pp >= 0 ? '+' : ''}${item.pp.toFixed(2)} pp${star}</span>
      </button>`;
    })
    .join('')}</div>`;
}

function attachPartnerClicks(container, onSelect) {
  container.querySelectorAll('.partner-row').forEach(btn => {
    btn.onclick = () => onSelect(Number(btn.dataset.cid));
  });
}

function renderCompleteTeamSection(el, onUpdate) {
  const finishers = computeTeamFinishers();
  const chips = store.pinnedIds
    .map(id => {
      const n = store.nodeById[id];
      return `<span class="chip">${n ? n.name : id}<button class="chip-x" data-unpin="${id}">×</button></span>`;
    })
    .join('');

  el.innerHTML = `
    <div>
      <div class="section-label">
        <span>Complete My Team (${store.pinnedIds.length}/5)</span>
        <button id="clearPinsBtn" class="icon-btn" style="padding:2px 7px;font-size:11px;">Clear</button>
      </div>
      <div class="chip-row" style="margin-bottom:10px;">${chips}</div>
      <div class="muted" style="font-size:11.5px;">Shift+Click champions on the canvas to add/remove them from your partial comp.</div>
    </div>
    <div>
      <div class="section-label"><span>Best Finishers</span><span class="mono">Pair Lift</span></div>
      <div class="partner-list">
        ${finishers
          .map(
            f => `<button class="partner-row" data-finisher="${f.node.id}">
              <span>${f.node.name} <span class="muted" style="font-size:11px;">${f.node.primary_role}</span></span>
              <span class="mono ${f.approxPp >= 0 ? 'pos' : 'neg'}">${f.approxPp >= 0 ? '+' : ''}${f.approxPp.toFixed(2)} pp</span>
            </button>`,
          )
          .join('')}
      </div>
    </div>
  `;
  el.querySelector('#clearPinsBtn').onclick = () => {
    store.pinnedIds = [];
    onUpdate();
  };
  el.querySelectorAll('[data-unpin]').forEach(btn => {
    btn.onclick = () => {
      store.pinnedIds = store.pinnedIds.filter(id => id !== Number(btn.dataset.unpin));
      onUpdate();
    };
  });
  el.querySelectorAll('[data-finisher]').forEach(btn => {
    btn.onclick = () => {
      const cid = Number(btn.dataset.finisher);
      if (store.pinnedIds.length < 5 && !store.pinnedIds.includes(cid)) store.pinnedIds.push(cid);
      onUpdate();
    };
  });
}

function renderChampionSection(el, handlers) {
  const n = store.nodeById[store.selectedId] || store.nodes[0];
  if (!n) return;
  const syn = store.edges
    .filter(e => e.source === n.id || e.target === n.id)
    .map(e => orientedRelation(e, n.id, false))
    .filter(r => r.partner);
  const topPos = syn.filter(r => r.pp > 0).sort((a, b) => b.pp - a.pp).slice(0, 6);
  const topNeg = syn.filter(r => r.pp < 0).sort((a, b) => a.pp - b.pp).slice(0, 4);

  const ctr = store.counterEdges
    .filter(e => e.source === n.id || e.target === n.id)
    .map(e => orientedRelation(e, n.id, true))
    .filter(r => r.partner);
  const strongVs = ctr.filter(r => r.pp > 0).sort((a, b) => b.pp - a.pp).slice(0, 5);
  const weakVs = ctr.filter(r => r.pp < 0).sort((a, b) => a.pp - b.pp).slice(0, 5);

  const soloPp = n.solo_logit * 25.0;
  const ciLo = (n.solo_ci90?.[0] ?? n.solo_logit) * 25.0;
  const ciHi = (n.solo_ci90?.[1] ?? n.solo_logit) * 25.0;
  const orbitBtn =
    store.activeTab !== 'orbit'
      ? '<button id="openOrbitBtn" class="icon-btn" style="width:100%;">Open in Orbit Focus</button>'
      : '';

  el.innerHTML = `
    <div class="champ-header">
      <div>
        <div class="champ-title">${n.name}</div>
        <div class="champ-sub">${n.primary_role} · Cluster #${n.community_id}</div>
      </div>
      <div class="stat-right">
        <div class="stat-main mono ${soloPp >= 0 ? 'pos' : 'neg'}">${soloPp >= 0 ? '+' : ''}${soloPp.toFixed(2)} pp</div>
        <div class="stat-ci mono">90% CI [${ciLo.toFixed(1)}, ${ciHi.toFixed(1)}]</div>
      </div>
    </div>
    ${orbitBtn}
    <div>
      <div class="section-label"><span>Top Synergies</span><span class="mono">Δ Win %</span></div>
      ${renderPartnerList(topPos, handlers.onSelect)}
    </div>
    <div>
      <div class="section-label"><span>Anti-Synergies</span><span class="mono">Δ Win %</span></div>
      ${renderPartnerList(topNeg, handlers.onSelect)}
    </div>
    <div>
      <div class="section-label"><span>Strong Against (Counters)</span><span class="mono">Head-to-Head</span></div>
      ${renderPartnerList(strongVs, handlers.onSelect)}
    </div>
    <div>
      <div class="section-label"><span>Weak Against (Countered By)</span><span class="mono">Head-to-Head</span></div>
      ${renderPartnerList(weakVs, handlers.onSelect)}
    </div>
  `;

  attachPartnerClicks(el, handlers.onSelect);
  const openBtn = el.querySelector('#openOrbitBtn');
  if (openBtn) openBtn.onclick = () => handlers.onOpenOrbit(n.id);
}

export function rerollLobby(onUpdate) {
  if (store.nodes.length < 10) return;
  const pool = store.nodes.slice().sort(() => Math.random() - 0.5);
  store.lobbyLocked = pool.slice(0, 5).map(n => n.id);
  store.lobbyBench = pool.slice(5, 10).map(n => n.id);
  store.previewTeamIds = null;
  runLobbyScoring(onUpdate);
}

export function addChampionToLobby(cid, onUpdate) {
  if (store.lobbyLocked.includes(cid) || store.lobbyBench.includes(cid)) return;
  if (store.lobbyLocked.length < 5) {
    store.lobbyLocked.push(cid);
  } else if (store.lobbyBench.length < 10) {
    store.lobbyBench.push(cid);
  } else {
    store.lobbyBench[store.lobbyBench.length - 1] = cid;
  }
  store.previewTeamIds = null;
  if (store.lobbyLocked.length === 5 && store.lobbyBench.length >= 1) {
    runLobbyScoring(onUpdate);
  } else {
    store.lobbyResponse = null;
    onUpdate();
  }
}

export function applyLobbySwap(rec, onUpdate) {
  const newLocked = rec.team_champion_ids.slice();
  const fullPool = [...store.lobbyLocked, ...store.lobbyBench];
  const newLockedSet = new Set(newLocked);
  store.lobbyLocked = newLocked;
  store.lobbyBench = fullPool.filter(id => !newLockedSet.has(id));
  store.previewTeamIds = null;
  runLobbyScoring(onUpdate);
}

export async function runLobbyScoring(onUpdate) {
  if (store.lobbyLocked.length !== 5 || store.lobbyBench.length < 1) {
    store.lobbyResponse = null;
    onUpdate();
    return;
  }
  const resp = await fetch('/v1/recommend', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      user_champion_id: store.lobbyLocked[0],
      teammate_champion_ids: store.lobbyLocked.slice(1),
      eligible_bench_champion_ids: store.lobbyBench,
      mode: store.lobbyMode,
      side: 'unknown',
      top_k: 5,
    }),
  });
  if (resp.ok) store.lobbyResponse = await resp.json();
  onUpdate();
}

function renderLobbySection(el, onUpdate) {
  const lockedChips = store.lobbyLocked
    .map((id, idx) => {
      const n = store.nodeById[id];
      const cls = idx === 0 ? 'chip user' : 'chip';
      return `<span class="${cls}">${idx === 0 ? 'You: ' : ''}${n ? n.name : id}<button class="chip-x" data-rm-locked="${id}">×</button></span>`;
    })
    .join('');
  const benchChips = store.lobbyBench
    .map(id => {
      const n = store.nodeById[id];
      return `<span class="chip bench">${n ? n.name : id}<button class="chip-x" data-rm-bench="${id}">×</button></span>`;
    })
    .join('');

  const curProb = store.lobbyResponse ? `${(store.lobbyResponse.current_win_prob * 100).toFixed(1)}%` : '—';
  const recsHtml = store.lobbyResponse
    ? store.lobbyResponse.recommendations
        .map((rec, idx) => {
          const teamNames = rec.team_champion_names.join(', ');
          const wp = (rec.win_prob * 100).toFixed(1);
          const delta = rec.win_prob_delta_pp;
          const dCls = delta >= 0 ? 'pos' : 'neg';
          const swaps =
            rec.swaps.map(s => `${s.drop_champion_name} → ${s.pick_champion_name}`).join('; ') ||
            'Keep current team';
          return `<div class="rec-item" data-rec-idx="${idx}" title="Click to apply this swap">
            <div class="rec-top">
              <strong>#${idx + 1} · ${swaps}</strong>
              <span class="mono ${dCls}">${wp}% (${delta >= 0 ? '+' : ''}${delta.toFixed(1)} pp)</span>
            </div>
            <div class="muted" style="font-size:11px;margin-top:2px;">${teamNames}</div>
            <div class="rec-meta">
              <div>Solo<strong class="mono">${rec.solo_delta_logit >= 0 ? '+' : ''}${(rec.solo_delta_logit * 25).toFixed(1)} pp</strong></div>
              <div>Synergy<strong class="mono">${rec.pair_delta_logit >= 0 ? '+' : ''}${(rec.pair_delta_logit * 25).toFixed(1)} pp</strong></div>
              <div>Macro<strong class="mono">${rec.macro_delta_logit >= 0 ? '+' : ''}${(rec.macro_delta_logit * 25).toFixed(1)} pp</strong></div>
            </div>
          </div>`;
        })
        .join('')
    : '<div class="muted" style="font-size:12px;">Click or search champions to fill 5 team slots + bench (or click Reroll).</div>';

  el.innerHTML = `
    <div class="lobby-bar">
      <div class="segmented">
        <button id="modeSolo" class="${store.lobbyMode === 'solo_swap' ? 'active' : ''}">Solo-Swap</button>
        <button id="modeFull" class="${store.lobbyMode === 'full_swap' ? 'active' : ''}">Full 3,003</button>
      </div>
      <div class="row-group">
        <button id="clearLobbyBtn" class="icon-btn">Clear</button>
        <button id="rerollBtn" class="icon-btn">Reroll</button>
      </div>
    </div>
    <div>
      <div class="section-label"><span>Your Team (${store.lobbyLocked.length}/5)</span><span class="mono">Est. win: ${curProb}</span></div>
      <div class="chip-row">${lockedChips || '<span class="muted">None selected</span>'}</div>
    </div>
    <div>
      <div class="section-label"><span>Bench (${store.lobbyBench.length}/10)</span><span class="muted">Click canvas or search to add</span></div>
      <div class="chip-row">${benchChips || '<span class="muted">None selected</span>'}</div>
    </div>
    <div>
      <div class="section-label"><span>Top Recommendations</span><span class="mono">Est. Win % (Δ pp)</span></div>
      ${recsHtml}
    </div>
  `;

  el.querySelector('#modeSolo').onclick = () => {
    store.lobbyMode = 'solo_swap';
    runLobbyScoring(onUpdate);
  };
  el.querySelector('#modeFull').onclick = () => {
    store.lobbyMode = 'full_swap';
    runLobbyScoring(onUpdate);
  };
  el.querySelector('#rerollBtn').onclick = () => rerollLobby(onUpdate);
  el.querySelector('#clearLobbyBtn').onclick = () => {
    store.lobbyLocked = [];
    store.lobbyBench = [];
    store.lobbyResponse = null;
    store.previewTeamIds = null;
    onUpdate();
  };
  el.querySelectorAll('[data-rm-locked]').forEach(btn => {
    btn.onclick = () => {
      store.lobbyLocked = store.lobbyLocked.filter(id => id !== Number(btn.dataset.rmLocked));
      store.previewTeamIds = null;
      runLobbyScoring(onUpdate);
    };
  });
  el.querySelectorAll('[data-rm-bench]').forEach(btn => {
    btn.onclick = () => {
      store.lobbyBench = store.lobbyBench.filter(id => id !== Number(btn.dataset.rmBench));
      store.previewTeamIds = null;
      runLobbyScoring(onUpdate);
    };
  });
  el.querySelectorAll('.rec-item').forEach(row => {
    const rec = store.lobbyResponse.recommendations[Number(row.dataset.recIdx)];
    row.onmouseenter = () => {
      store.previewTeamIds = rec.team_champion_ids;
      row.classList.add('previewed');
    };
    row.onmouseleave = () => {
      store.previewTeamIds = null;
      row.classList.remove('previewed');
    };
    row.onclick = () => applyLobbySwap(rec, onUpdate);
  });
}

export function renderInspector(handlers) {
  const el = document.getElementById('inspector');
  if (store.activeTab === 'lobby') {
    renderLobbySection(el, handlers.onUpdate);
  } else if (store.pinnedIds.length >= 2) {
    renderCompleteTeamSection(el, handlers.onUpdate);
  } else {
    renderChampionSection(el, handlers);
  }
}
