/** Centralized application state and pure relation/synergy queries. */

export const ROLE_ORDER = ['Tank', 'Fighter', 'Marksman', 'Support', 'Mage', 'Assassin', 'Unknown'];

export const ROLE_TOKENS = {
  Tank: '--role-tank',
  Marksman: '--role-marksman',
  Mage: '--role-mage',
  Support: '--role-support',
  Fighter: '--role-fighter',
  Assassin: '--role-assassin',
  Unknown: '--role-other',
};

export const store = {
  graphData: null,
  nodes: [],
  edges: [],
  counterEdges: [],
  nodeById: {},
  pairLookup: {},
  roleSectors: [],
  orbitEntries: [],
  imgCache: {},

  // View & filter state
  activeTab: 'constellation', // 'constellation' | 'orbit' | 'playstyle' | 'lobby'
  relationMode: 'synergy', // 'synergy' | 'counter'
  selectedRole: 'ALL',
  minLiftPp: 0.2,
  showUncertain: true,
  showAnti: true,

  // Selection & hover
  selectedId: null,
  pinnedIds: [],
  hoveredId: null,
  hoveredEdge: null,

  // Camera
  dims: { width: 920, height: 660 },
  camX: 0,
  camY: 0,
  camScale: 1,
  targetCam: null,

  // Lobby Draft state
  lobbyMode: 'solo_swap',
  lobbyLocked: [],
  lobbyBench: [],
  lobbyResponse: null,
  previewTeamIds: null,
};

export function pairKey(a, b) {
  return a < b ? `${a}:${b}` : `${b}:${a}`;
}

export function orientedRelation(edge, champId, isCounter) {
  const isSource = edge.source === champId;
  const sign = !isCounter || isSource ? 1 : -1;
  const pp = sign * edge.approx_pp;
  const logit = sign * (isCounter ? edge.counter_logit : edge.pair_logit);
  const ci90 = sign === 1 ? edge.ci90 : [-edge.ci90[1], -edge.ci90[0]];
  const partner = store.nodeById[isSource ? edge.target : edge.source];
  return { edge, partner, pp, logit, ci90, isCounter };
}

export function getBackgroundChords() {
  const src = store.relationMode === 'counter' ? store.counterEdges : store.edges;
  const base = src.filter(e => {
    if (!store.showUncertain && !e.excludes_zero) return false;
    if (store.relationMode === 'synergy' && e.approx_pp < 0 && !store.showAnti) return false;
    return Math.abs(e.approx_pp) >= store.minLiftPp;
  });
  if (base.length <= 240) return base;

  const keep = new Set();
  const byNode = {};
  base.forEach(e => {
    (byNode[e.source] ||= []).push(e);
    (byNode[e.target] ||= []).push(e);
  });
  Object.values(byNode).forEach(list => {
    list.sort((a, b) => Math.abs(b.approx_pp) - Math.abs(a.approx_pp)).slice(0, 2).forEach(e => keep.add(e));
  });
  return Array.from(keep);
}

export function getFocusRelations(cid) {
  if (!cid) return [];
  const isCounter = store.relationMode === 'counter';
  const src = isCounter ? store.counterEdges : store.edges;
  const rel = src
    .filter(e => (e.source === cid || e.target === cid) && (store.showUncertain || e.excludes_zero))
    .map(e => orientedRelation(e, cid, isCounter))
    .filter(r => r.partner && (r.pp >= 0 || store.showAnti) && Math.abs(r.pp) >= store.minLiftPp);
  const pos = rel.filter(r => r.pp > 0).sort((a, b) => b.pp - a.pp).slice(0, 8);
  const neg = rel.filter(r => r.pp < 0).sort((a, b) => a.pp - b.pp).slice(0, 4);
  return [...pos, ...neg];
}

export function computeTeamFinishers() {
  if (store.pinnedIds.length < 2 || store.pinnedIds.length >= 5) return [];
  const pinnedSet = new Set(store.pinnedIds);
  return store.nodes
    .filter(n => !pinnedSet.has(n.id))
    .map(n => {
      let pairSum = 0;
      store.pinnedIds.forEach(pid => {
        const e = store.pairLookup[pairKey(n.id, pid)];
        if (e) pairSum += e.pair_logit;
      });
      return { node: n, pairSum, totalScore: n.solo_logit + pairSum, approxPp: pairSum * 25.0 };
    })
    .sort((a, b) => b.totalScore - a.totalScore)
    .slice(0, 5);
}

export function screenToWorld(sx, sy) {
  return { x: (sx - store.camX) / store.camScale, y: (sy - store.camY) / store.camScale };
}
