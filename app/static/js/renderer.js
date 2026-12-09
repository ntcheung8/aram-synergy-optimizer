/** Canvas renderer, animation loop step, hit-testing, and edge tooltip rendering. */

import { chordControlPoint, convexHull } from './layouts.js';
import {
  ROLE_TOKENS,
  computeTeamFinishers,
  getBackgroundChords,
  getFocusRelations,
  orientedRelation,
  pairKey,
  screenToWorld,
  store,
} from './state.js';

export function themeVars() {
  const s = getComputedStyle(document.documentElement);
  const g = name => s.getPropertyValue(name).trim();
  const roleColors = {};
  Object.entries(ROLE_TOKENS).forEach(([k, v]) => {
    roleColors[k] = g(v) || '#7a7a75';
  });
  return {
    fg: g('--fg'),
    muted: g('--muted'),
    faint: g('--faint'),
    surface: g('--surface'),
    border: g('--border'),
    pos: g('--pos'),
    neg: g('--neg'),
    preview: g('--preview'),
    hullFill: g('--hull-fill'),
    hullStroke: g('--hull-stroke'),
    ringGuide: g('--ring-guide'),
    roleColors,
  };
}

function getChampImage(node) {
  if (!node?.icon_url) return null;
  if (!store.imgCache[node.id]) {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.src = node.icon_url;
    store.imgCache[node.id] = img;
  }
  const img = store.imgCache[node.id];
  return img.complete && img.naturalWidth > 0 ? img : null;
}

function drawPortraitCircle(ctx, node, x, y, r, ringColor, ringWidth) {
  ctx.save();
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.closePath();
  ctx.clip();
  const img = getChampImage(node);
  if (img) {
    ctx.drawImage(img, x - r, y - r, r * 2, r * 2);
  } else {
    ctx.fillStyle = ringColor;
    ctx.fill();
  }
  ctx.restore();
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.strokeStyle = ringColor;
  ctx.lineWidth = ringWidth;
  ctx.stroke();
}

export function stepAnimation() {
  const usePlaystyle = store.activeTab === 'playstyle';
  store.nodes.forEach(n => {
    const tx = usePlaystyle ? n.px : n.rx;
    const ty = usePlaystyle ? n.py : n.ry;
    n.drawX = n.drawX === undefined ? tx : n.drawX + (tx - n.drawX) * 0.16;
    n.drawY = n.drawY === undefined ? ty : n.drawY + (ty - n.drawY) * 0.16;
  });
  if (store.targetCam) {
    store.camX += (store.targetCam.x - store.camX) * 0.18;
    store.camY += (store.targetCam.y - store.camY) * 0.18;
    store.camScale += (store.targetCam.s - store.camScale) * 0.18;
    if (
      Math.abs(store.camX - store.targetCam.x) < 0.4 &&
      Math.abs(store.camY - store.targetCam.y) < 0.4 &&
      Math.abs(store.camScale - store.targetCam.s) < 0.004
    ) {
      store.camX = store.targetCam.x;
      store.camY = store.targetCam.y;
      store.camScale = store.targetCam.s;
      store.targetCam = null;
    }
  }
}

function drawRoleSectorArcs(ctx, T, focusId) {
  const cx = store.dims.width / 2;
  const cy = store.dims.height / 2;
  store.roleSectors.forEach(sec => {
    const roleCol = T.roleColors[sec.role] || T.muted;
    const active = store.selectedRole === 'ALL' || store.selectedRole === sec.role;
    ctx.beginPath();
    ctx.arc(cx, cy, sec.radius + 14, sec.startAngle, sec.endAngle);
    ctx.strokeStyle = roleCol;
    ctx.globalAlpha = active ? (focusId ? 0.35 : 0.72) : 0.12;
    ctx.lineWidth = 3;
    ctx.stroke();
    ctx.globalAlpha = 1;

    const mid = (sec.startAngle + sec.endAngle) / 2;
    const lx = cx + Math.cos(mid) * (sec.radius + 32);
    const ly = cy + Math.sin(mid) * (sec.radius + 32);
    ctx.font = '600 10.5px Inter, system-ui, sans-serif';
    ctx.fillStyle = active ? roleCol : T.faint;
    ctx.textAlign = Math.cos(mid) > 0.25 ? 'left' : Math.cos(mid) < -0.25 ? 'right' : 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(sec.role.toUpperCase(), lx, ly);
  });
}

function drawPlaystyleHulls(ctx, T) {
  const byCluster = {};
  store.nodes.forEach(n => {
    const cid = n.community_id ?? 0;
    (byCluster[cid] ||= []).push(n);
  });
  Object.values(byCluster).forEach(list => {
    if (list.length < 3) return;
    const hull = convexHull(list.map(n => ({ x: n.drawX, y: n.drawY })));
    if (hull.length < 3) return;
    ctx.beginPath();
    hull.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
    ctx.closePath();
    ctx.fillStyle = T.hullFill;
    ctx.fill();
    ctx.strokeStyle = T.hullStroke;
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.stroke();
    ctx.setLineDash([]);

    const topRole = Object.entries(
      list.reduce((acc, n) => {
        acc[n.primary_role] = (acc[n.primary_role] || 0) + 1;
        return acc;
      }, {}),
    ).sort((a, b) => b[1] - a[1])[0][0];
    const hx = hull.reduce((s, p) => s + p.x, 0) / hull.length;
    const hy = Math.min(...hull.map(p => p.y)) - 12;
    ctx.font = '600 10px Inter, system-ui, sans-serif';
    ctx.fillStyle = T.muted;
    ctx.textAlign = 'center';
    ctx.fillText(`${topRole.toUpperCase()} CLUSTER`, hx, hy);
  });
}

function drawOrbitView(ctx, T) {
  const centerNode = store.nodeById[store.selectedId] || store.nodes[0];
  if (!centerNode) return;
  const cx = store.dims.width / 2;
  const cy = store.dims.height / 2;
  const maxR = Math.min(store.dims.width * 0.36, store.dims.height * 0.39);
  const minR = maxR * 0.56;

  // Concentric guide rings
  [minR, (minR + maxR) / 2, maxR].forEach(rad => {
    ctx.beginPath();
    ctx.arc(cx, cy, rad, 0, Math.PI * 2);
    ctx.strokeStyle = T.ringGuide;
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 4]);
    ctx.stroke();
  });
  ctx.setLineDash([]);

  // Left / right hemisphere headings
  ctx.font = '600 10.5px Inter, system-ui, sans-serif';
  ctx.textBaseline = 'top';
  ctx.fillStyle = T.pos;
  ctx.textAlign = 'right';
  const posHeader = store.relationMode === 'counter' ? 'STRONG AGAINST →' : 'SYNERGY PARTNERS →';
  const negHeader = store.relationMode === 'counter' ? '← COUNTERED BY' : '← ANTI-SYNERGY';
  ctx.fillText(posHeader, cx + maxR + 24, cy - maxR - 20);
  if (store.showAnti) {
    ctx.fillStyle = T.neg;
    ctx.textAlign = 'left';
    ctx.fillText(negHeader, cx - maxR - 24, cy - maxR - 20);
  }

  // Spokes & inline delta labels
  store.orbitEntries.forEach(item => {
    const isHover = store.hoveredId === item.node.id || store.hoveredEdge === item.edge;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(item.x, item.y);
    ctx.strokeStyle = item.isPos ? T.pos : T.neg;
    ctx.lineWidth = isHover ? 2.8 : 1.2 + Math.min(2.4, Math.abs(item.pp) * 0.9);
    ctx.globalAlpha = isHover ? 0.95 : item.edge.excludes_zero ? 0.72 : 0.36;
    if (!item.isPos || !item.edge.excludes_zero) ctx.setLineDash(item.isPos ? [3, 4] : [5, 4]);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;

    const lx = cx * 0.42 + item.x * 0.58;
    const ly = cy * 0.42 + item.y * 0.58;
    const label = `${item.pp >= 0 ? '+' : ''}${item.pp.toFixed(1)} pp`;
    ctx.font = '500 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
    const w = ctx.measureText(label).width + 10;
    ctx.fillStyle = T.surface;
    ctx.fillRect(lx - w / 2, ly - 8, w, 16);
    ctx.fillStyle = item.isPos ? T.pos : T.neg;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(label, lx, ly);
  });

  // Satellite portraits
  store.orbitEntries.forEach(item => {
    const roleCol = T.roleColors[item.node.primary_role] || T.muted;
    const isHover = store.hoveredId === item.node.id;
    drawPortraitCircle(ctx, item.node, item.x, item.y, isHover ? item.r + 3 : item.r, roleCol, isHover ? 3 : 2);
    ctx.font = `${isHover ? '600' : '500'} 11.5px Inter, system-ui, sans-serif`;
    ctx.fillStyle = T.fg;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText(item.node.name, item.x, item.y + item.r + 6);
  });

  // Hero center portrait
  drawPortraitCircle(ctx, centerNode, cx, cy, 34, T.roleColors[centerNode.primary_role] || T.fg, 3.5);
  ctx.font = '600 13px Inter, system-ui, sans-serif';
  ctx.fillStyle = T.fg;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  ctx.fillText(centerNode.name, cx, cy + 40);
}

function drawNetworkView(ctx, T) {
  const focusId = store.hoveredId || store.selectedId;
  const focusRels = focusId ? getFocusRelations(focusId) : [];
  const focusNeighbors = new Set(focusRels.map(r => r.partner.id));
  const pinnedSet = new Set(store.pinnedIds);
  const finishers = computeTeamFinishers();
  const finisherSet = new Set(finishers.map(f => f.node.id));
  const lobbyTeam = store.activeTab === 'lobby' ? store.previewTeamIds || store.lobbyLocked : [];
  const lobbySet = new Set(lobbyTeam);

  if (store.activeTab === 'playstyle') {
    drawPlaystyleHulls(ctx, T);
  } else {
    drawRoleSectorArcs(ctx, T, focusId);
  }

  // Ambient background chords
  const bgEdges = getBackgroundChords();
  bgEdges.forEach(e => {
    const a = store.nodeById[e.source];
    const b = store.nodeById[e.target];
    if (!a || !b) return;
    if (
      store.selectedRole !== 'ALL' &&
      a.primary_role !== store.selectedRole &&
      b.primary_role !== store.selectedRole
    ) {
      return;
    }
    const cp = chordControlPoint(a, b);
    ctx.beginPath();
    ctx.moveTo(a.drawX, a.drawY);
    ctx.quadraticCurveTo(cp.cx, cp.cy, b.drawX, b.drawY);
    const isPos = e.approx_pp >= 0;
    ctx.strokeStyle = isPos ? T.pos : T.neg;
    const isFocusEdge = focusId && (e.source === focusId || e.target === focusId);
    if (isFocusEdge) return; // drawn crisp in focus pass
    const dim = focusId || lobbyTeam.length > 0 || store.pinnedIds.length >= 2;
    ctx.globalAlpha = dim ? 0.045 : e.excludes_zero ? 0.24 : 0.11;
    ctx.lineWidth = store.hoveredEdge === e ? 2.4 : 0.85;
    if (!isPos) ctx.setLineDash([3, 3]);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
  });

  // Crisp focus chords
  if (focusId) {
    const center = store.nodeById[focusId];
    focusRels.forEach(rel => {
      const a = center;
      const b = rel.partner;
      const cp = chordControlPoint(a, b);
      ctx.beginPath();
      ctx.moveTo(a.drawX, a.drawY);
      ctx.quadraticCurveTo(cp.cx, cp.cy, b.drawX, b.drawY);
      const isPos = rel.pp >= 0;
      ctx.strokeStyle = isPos ? T.pos : T.neg;
      ctx.lineWidth = store.hoveredEdge === rel.edge ? 3.2 : 1.1 + Math.min(2.4, Math.abs(rel.pp) * 0.95);
      ctx.globalAlpha = rel.edge.excludes_zero ? 0.85 : 0.45;
      if (!isPos) ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    });
  }

  // Shift+Click "Complete My Team" beams
  if (store.pinnedIds.length >= 2) {
    finishers.forEach(f => {
      store.pinnedIds.forEach(pid => {
        const p = store.nodeById[pid];
        if (!p) return;
        const cp = chordControlPoint(p, f.node);
        ctx.beginPath();
        ctx.moveTo(p.drawX, p.drawY);
        ctx.quadraticCurveTo(cp.cx, cp.cy, f.node.drawX, f.node.drawY);
        ctx.strokeStyle = T.preview;
        ctx.lineWidth = 1.6;
        ctx.globalAlpha = 0.72;
        ctx.stroke();
        ctx.globalAlpha = 1;
      });
    });
  }

  // Lobby 5-champion clique chords
  if (lobbyTeam.length >= 2) {
    for (let i = 0; i < lobbyTeam.length; i++) {
      for (let j = i + 1; j < lobbyTeam.length; j++) {
        const a = store.nodeById[lobbyTeam[i]];
        const b = store.nodeById[lobbyTeam[j]];
        if (!a || !b) continue;
        const e = store.pairLookup[pairKey(a.id, b.id)];
        const cp = chordControlPoint(a, b);
        ctx.beginPath();
        ctx.moveTo(a.drawX, a.drawY);
        ctx.quadraticCurveTo(cp.cx, cp.cy, b.drawX, b.drawY);
        ctx.strokeStyle = store.previewTeamIds ? T.preview : e && e.approx_pp < 0 ? T.neg : T.pos;
        ctx.lineWidth = 2.0;
        ctx.globalAlpha = 0.75;
        ctx.stroke();
        ctx.globalAlpha = 1;
      }
    }
  }

  // Nodes (crisp rim pips -> portraits on focus/pin/lobby)
  const important = [];
  store.nodes.forEach(n => {
    const isSelected = n.id === store.selectedId;
    const isHovered = n.id === store.hoveredId;
    const isPinned = pinnedSet.has(n.id);
    const isLobby = lobbySet.has(n.id);
    const isFinisher = finisherSet.has(n.id);
    const isNeighbor = focusNeighbors.has(n.id);
    if (isSelected || isHovered || isPinned || isLobby || isFinisher || isNeighbor) {
      important.push({ n, isSelected, isHovered, isPinned, isLobby, isFinisher, isNeighbor });
      return;
    }
    const roleActive = store.selectedRole === 'ALL' || n.primary_role === store.selectedRole;
    const dim = Boolean(focusId || lobbyTeam.length > 0 || store.pinnedIds.length >= 2 || !roleActive);
    const r = store.activeTab === 'playstyle' ? 4.8 : 4.2;
    ctx.beginPath();
    ctx.arc(n.drawX, n.drawY, r, 0, Math.PI * 2);
    ctx.fillStyle = T.roleColors[n.primary_role] || T.muted;
    ctx.globalAlpha = dim ? 0.22 : 0.82;
    ctx.fill();
    ctx.globalAlpha = 1;
  });

  // Draw prominent portraits on top
  important.forEach(({ n, isSelected, isHovered, isPinned, isLobby, isFinisher }) => {
    const r = isSelected || isHovered ? 16 : isLobby || isPinned ? 14 : isFinisher ? 13 : 11;
    const ring = isPinned || isFinisher ? T.preview : isLobby && store.previewTeamIds ? T.preview : T.roleColors[n.primary_role] || T.fg;
    drawPortraitCircle(ctx, n, n.drawX, n.drawY, r, ring, isSelected || isHovered ? 2.6 : 1.8);

    ctx.font = `${isSelected || isHovered ? '600' : '500'} 11px Inter, system-ui, sans-serif`;
    ctx.fillStyle = T.fg;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillText(n.name, n.drawX, n.drawY + r + 3);
  });
}

const VIEWS = {
  orbit: drawOrbitView,
  constellation: drawNetworkView,
  playstyle: drawNetworkView,
  lobby: drawNetworkView,
};

export function draw(ctx) {
  const T = themeVars();
  ctx.clearRect(0, 0, store.dims.width, store.dims.height);
  ctx.save();
  ctx.translate(store.camX, store.camY);
  ctx.scale(store.camScale, store.camScale);
  (VIEWS[store.activeTab] || drawNetworkView)(ctx, T);
  ctx.restore();
}

export function hitTestNode(canvas, clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  const w = screenToWorld(clientX - rect.left, clientY - rect.top);

  if (store.activeTab === 'orbit') {
    const cx = store.dims.width / 2;
    const cy = store.dims.height / 2;
    if (Math.hypot(w.x - cx, w.y - cy) <= 36) {
      return store.nodeById[store.selectedId] || store.nodes[0] || null;
    }
    for (const item of store.orbitEntries) {
      if (Math.hypot(w.x - item.x, w.y - item.y) <= item.r + 6) return item.node;
    }
    return null;
  }

  let best = null;
  let bestD = 18 / store.camScale;
  for (const n of store.nodes) {
    if (n.drawX === undefined) continue;
    const d = Math.hypot(w.x - n.drawX, w.y - n.drawY);
    if (d < bestD) {
      bestD = d;
      best = n;
    }
  }
  return best;
}

export function hitTestEdge(w) {
  if (store.activeTab === 'orbit') {
    const cx = store.dims.width / 2;
    const cy = store.dims.height / 2;
    for (const item of store.orbitEntries) {
      const dx = item.x - cx;
      const dy = item.y - cy;
      const len2 = dx * dx + dy * dy || 1;
      const t = Math.max(0.15, Math.min(0.85, ((w.x - cx) * dx + (w.y - cy) * dy) / len2));
      const d = Math.hypot(w.x - (cx + t * dx), w.y - (cy + t * dy));
      if (d < 8) return item.edge;
    }
    return null;
  }

  const focusId = store.hoveredId || store.selectedId;
  const candidates = focusId ? getFocusRelations(focusId).map(r => r.edge) : getBackgroundChords();
  let best = null;
  let bestD = 7 / store.camScale;
  for (const e of candidates) {
    const a = store.nodeById[e.source];
    const b = store.nodeById[e.target];
    if (!a || !b) continue;
    const cp = chordControlPoint(a, b);
    for (const t of [0.25, 0.5, 0.75]) {
      const u = 1 - t;
      const px = u * u * a.drawX + 2 * u * t * cp.cx + t * t * b.drawX;
      const py = u * u * a.drawY + 2 * u * t * cp.cy + t * t * b.drawY;
      const d = Math.hypot(w.x - px, w.y - py);
      if (d < bestD) {
        bestD = d;
        best = e;
      }
    }
  }
  return best;
}

export function showEdgeTooltip(tooltipEl, e, sx, sy) {
  if (!e) {
    tooltipEl.style.display = 'none';
    return;
  }
  const isCounter = store.relationMode === 'counter';
  const focusId = store.hoveredId || store.selectedId;
  let title;
  let pp;
  let ci;
  if (isCounter && focusId && (e.source === focusId || e.target === focusId)) {
    const rel = orientedRelation(e, focusId, true);
    const me = store.nodeById[focusId];
    title = `${me.name} vs ${rel.partner.name}`;
    pp = rel.pp;
    ci = rel.ci90;
  } else {
    const a = store.nodeById[e.source];
    const b = store.nodeById[e.target];
    title = isCounter ? `${a.name} vs ${b.name}` : `${a.name} + ${b.name}`;
    pp = e.approx_pp;
    ci = e.ci90;
  }
  const loPp = ci[0] * 25.0;
  const hiPp = ci[1] * 25.0;
  const clamp = v => Math.max(0, Math.min(100, 50 + v * 12));
  const left = clamp(loPp);
  const width = Math.max(3, clamp(hiPp) - left);
  const cls = pp >= 0 ? 'pos' : 'neg';
  const color = pp >= 0 ? 'var(--pos)' : 'var(--neg)';
  const kindLabel = isCounter ? 'Counter edge' : 'Synergy lift';
  const sigText = e.excludes_zero ? '90% CI excludes 0' : '90% CI crosses 0 (uncertain)';

  tooltipEl.innerHTML = `
    <div style="font-weight:600;margin-bottom:2px;">${title}</div>
    <div style="display:flex;justify-content:space-between;gap:12px;">
      <span class="muted">${kindLabel}</span>
      <span class="mono ${cls}" style="font-weight:600;">${pp >= 0 ? '+' : ''}${pp.toFixed(2)} pp</span>
    </div>
    <div class="ci-bar-track">
      <div class="ci-bar-zero"></div>
      <div class="ci-bar-span" style="left:${left}%;width:${width}%;background:${color};"></div>
    </div>
    <div class="mono muted" style="font-size:10.5px;display:flex;justify-content:space-between;">
      <span>[${loPp.toFixed(1)}, ${hiPp.toFixed(1)}] pp</span>
      <span>${sigText}</span>
    </div>
  `;
  tooltipEl.style.display = 'block';
  tooltipEl.style.left = `${Math.min(store.dims.width - 210, sx + 14)}px`;
  tooltipEl.style.top = `${Math.max(10, sy - 16)}px`;
}
