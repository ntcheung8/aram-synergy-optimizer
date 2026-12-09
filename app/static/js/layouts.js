/** Pure geometry calculators for Constellation, Orbit Focus, and Playstyle Map layouts. */

import { ROLE_ORDER, orientedRelation, store } from './state.js';

export function computeLayouts() {
  const { nodes, dims } = store;
  if (!nodes.length) return;
  const cx = dims.width / 2;
  const cy = dims.height / 2;
  const ringR = Math.min(dims.width, dims.height) * 0.405;

  // 1. Radial Chord Constellation grouped by role, sorted by solo_logit
  const grouped = {};
  nodes.forEach(n => { (grouped[n.primary_role] ||= []).push(n); });
  const activeRoles = ROLE_ORDER.filter(r => grouped[r]?.length);
  const sectorGap = 0.075;
  const availAngle = Math.PI * 2 - activeRoles.length * sectorGap;
  let cursor = -Math.PI / 2;

  store.roleSectors = [];
  activeRoles.forEach(role => {
    const list = grouped[role].slice().sort((a, b) => b.solo_logit - a.solo_logit);
    const span = (list.length / nodes.length) * availAngle;
    const startA = cursor;
    const endA = cursor + span;
    store.roleSectors.push({ role, startAngle: startA, endAngle: endA, count: list.length, radius: ringR });
    list.forEach((n, idx) => {
      const frac = list.length === 1 ? 0.5 : idx / (list.length - 1);
      const angle = startA + frac * span;
      n.angle = angle;
      n.rx = cx + Math.cos(angle) * ringR;
      n.ry = cy + Math.sin(angle) * ringR;
    });
    cursor = endA + sectorGap;
  });

  // 2. 2D Playstyle Map (PCA/UMAP coordinates)
  const xs = nodes.map(n => n.umap_x || 0);
  const ys = nodes.map(n => n.umap_y || 0);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const pad = 82;
  const spanX = Math.max(1e-6, maxX - minX);
  const spanY = Math.max(1e-6, maxY - minY);
  nodes.forEach(n => {
    n.px = pad + ((n.umap_x - minX) / spanX) * (dims.width - 2 * pad);
    n.py = pad + ((n.umap_y - minY) / spanY) * (dims.height - 2 * pad);
  });

  computeOrbitLayout();
}

export function computeOrbitLayout() {
  store.orbitEntries = [];
  const centerNode = store.nodeById[store.selectedId] || store.nodes[0];
  if (!centerNode) return;

  const cx = store.dims.width / 2;
  const cy = store.dims.height / 2;
  const maxR = Math.min(store.dims.width * 0.36, store.dims.height * 0.39);
  const minR = maxR * 0.56;

  const isCounter = store.relationMode === 'counter';
  const srcEdges = isCounter ? store.counterEdges : store.edges;
  const rel = srcEdges
    .filter(e => e.source === centerNode.id || e.target === centerNode.id)
    .map(e => orientedRelation(e, centerNode.id, isCounter))
    .filter(item => item.partner && (store.showUncertain || item.edge.excludes_zero));

  const positives = rel.filter(r => r.pp > 0).sort((a, b) => b.pp - a.pp).slice(0, 8);
  const negatives = store.showAnti
    ? rel.filter(r => r.pp < 0).sort((a, b) => a.pp - b.pp).slice(0, 5)
    : [];

  const maxPos = Math.max(0.5, ...positives.map(p => p.pp));
  positives.forEach((item, i) => {
    const t = positives.length === 1 ? 0.5 : i / (positives.length - 1);
    const angle = -1.18 + t * 2.36;
    const dist = maxR - Math.min(1, item.pp / maxPos) * (maxR - minR);
    store.orbitEntries.push({
      ...item, node: item.partner, isPos: true,
      x: cx + Math.cos(angle) * dist, y: cy + Math.sin(angle) * dist, r: 20,
    });
  });

  const maxNeg = Math.max(0.5, ...negatives.map(p => Math.abs(p.pp)));
  negatives.forEach((item, i) => {
    const t = negatives.length === 1 ? 0.5 : i / (negatives.length - 1);
    const angle = Math.PI - 0.92 + t * 1.84;
    const dist = maxR - Math.min(1, Math.abs(item.pp) / maxNeg) * (maxR - minR);
    store.orbitEntries.push({
      ...item, node: item.partner, isPos: false,
      x: cx + Math.cos(angle) * dist, y: cy + Math.sin(angle) * dist, r: 18,
    });
  });
}

export function convexHull(pts) {
  if (pts.length < 3) return pts;
  const sorted = pts.slice().sort((a, b) => a.x - b.x || a.y - b.y);
  const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const lower = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  upper.pop();
  lower.pop();
  return lower.concat(upper);
}

export function chordControlPoint(a, b) {
  const cx = store.dims.width / 2;
  const cy = store.dims.height / 2;
  const mx = (a.drawX + b.drawX) / 2;
  const my = (a.drawY + b.drawY) / 2;
  if (store.activeTab === 'constellation' || store.activeTab === 'lobby') {
    return { cx: mx * 0.25 + cx * 0.75, cy: my * 0.25 + cy * 0.75 };
  }
  const dx = b.drawX - a.drawX, dy = b.drawY - a.drawY;
  const dist = Math.sqrt(dx * dx + dy * dy) || 1;
  const bend = Math.max(8, Math.min(24, dist * 0.12));
  return { cx: mx - (dy / dist) * bend, cy: my + (dx / dist) * bend };
}
