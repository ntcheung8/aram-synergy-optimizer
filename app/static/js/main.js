/** Application entry point: event wiring, API bootstrap, and animation loop. */

import {
  addChampionToLobby,
  renderInspector,
  renderRoleControls,
  rerollLobby,
} from './inspector.js';
import { computeLayouts, computeOrbitLayout } from './layouts.js';
import {
  draw,
  hitTestEdge,
  hitTestNode,
  showEdgeTooltip,
  stepAnimation,
} from './renderer.js';
import { pairKey, screenToWorld, store } from './state.js';

const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const tooltip = document.getElementById('tooltip');
const searchInput = document.getElementById('searchInput');
const searchDropdown = document.getElementById('searchDropdown');

let isDragging = false;
let dragStart = null;
let dragMoved = false;

function refreshUI() {
  renderInspector({
    onUpdate: refreshUI,
    onSelect: selectChampion,
    onOpenOrbit: cid => {
      store.selectedId = cid;
      setTab('orbit');
    },
  });
}

function resetCamera() {
  store.targetCam = { x: 0, y: 0, s: 1 };
}

function selectChampion(cid) {
  store.selectedId = cid;
  if (store.activeTab === 'orbit') computeOrbitLayout();
  refreshUI();
}

function setTab(tab) {
  store.activeTab = tab;
  store.previewTeamIds = null;
  document.getElementById('tabConstellation').classList.toggle('active', tab === 'constellation');
  document.getElementById('tabOrbit').classList.toggle('active', tab === 'orbit');
  document.getElementById('tabPlaystyle').classList.toggle('active', tab === 'playstyle');
  document.getElementById('tabLobby').classList.toggle('active', tab === 'lobby');
  if (tab === 'orbit') computeOrbitLayout();
  if (tab === 'lobby' && store.lobbyLocked.length === 0) rerollLobby(refreshUI);
  resetCamera();
  refreshUI();
}

function setRelationMode(mode) {
  store.relationMode = mode;
  document.getElementById('relSynergy').classList.toggle('active', mode === 'synergy');
  document.getElementById('relCounter').classList.toggle('active', mode === 'counter');
  if (store.activeTab === 'orbit') computeOrbitLayout();
}

function resizeCanvas() {
  const stage = canvas.parentElement;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  store.dims.width = stage.clientWidth;
  store.dims.height = stage.clientHeight;
  canvas.width = Math.floor(store.dims.width * dpr);
  canvas.height = Math.floor(store.dims.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  computeLayouts();
}

function wireCanvasEvents() {
  canvas.addEventListener('pointerdown', e => {
    isDragging = true;
    dragMoved = false;
    dragStart = { x: e.clientX, y: e.clientY, cx: store.camX, cy: store.camY };
    store.targetCam = null;
  });

  canvas.addEventListener('pointermove', e => {
    const rect = canvas.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    if (isDragging && dragStart) {
      const dx = e.clientX - dragStart.x;
      const dy = e.clientY - dragStart.y;
      if (Math.hypot(dx, dy) > 4) dragMoved = true;
      if (dragMoved) {
        store.camX = dragStart.cx + dx;
        store.camY = dragStart.cy + dy;
        canvas.style.cursor = 'grabbing';
        return;
      }
    }
    const hitNode = hitTestNode(canvas, e.clientX, e.clientY);
    store.hoveredId = hitNode ? hitNode.id : null;
    if (hitNode) {
      store.hoveredEdge = null;
      showEdgeTooltip(tooltip, null, 0, 0);
      canvas.style.cursor = 'pointer';
    } else {
      const hitE = hitTestEdge(screenToWorld(sx, sy));
      store.hoveredEdge = hitE;
      showEdgeTooltip(tooltip, hitE, sx, sy);
      canvas.style.cursor = hitE ? 'pointer' : 'grab';
    }
  });

  canvas.addEventListener('pointerup', e => {
    const wasDrag = dragMoved;
    isDragging = false;
    dragStart = null;
    dragMoved = false;
    canvas.style.cursor = 'default';
    if (wasDrag) return;

    const hit = hitTestNode(canvas, e.clientX, e.clientY);
    if (!hit) return;

    if (store.activeTab === 'lobby') {
      addChampionToLobby(hit.id, refreshUI);
    } else if (e.shiftKey) {
      const idx = store.pinnedIds.indexOf(hit.id);
      if (idx >= 0) store.pinnedIds.splice(idx, 1);
      else if (store.pinnedIds.length < 5) store.pinnedIds.push(hit.id);
      refreshUI();
    } else {
      selectChampion(hit.id);
    }
  });

  canvas.addEventListener('dblclick', e => {
    const hit = hitTestNode(canvas, e.clientX, e.clientY);
    if (!hit) return;
    store.selectedId = hit.id;
    setTab('orbit');
  });

  canvas.addEventListener('pointerleave', () => {
    isDragging = false;
    store.hoveredId = null;
    store.hoveredEdge = null;
    showEdgeTooltip(tooltip, null, 0, 0);
  });

  canvas.addEventListener(
    'wheel',
    e => {
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const factor = e.deltaY < 0 ? 1.12 : 0.89;
      const next = Math.max(0.5, Math.min(3.2, store.camScale * factor));
      const ratio = next / store.camScale;
      store.camX = mx - (mx - store.camX) * ratio;
      store.camY = my - (my - store.camY) * ratio;
      store.camScale = next;
      store.targetCam = null;
    },
    { passive: false },
  );
}

function wireToolbarEvents() {
  document.getElementById('tabConstellation').onclick = () => setTab('constellation');
  document.getElementById('tabOrbit').onclick = () => setTab('orbit');
  document.getElementById('tabPlaystyle').onclick = () => setTab('playstyle');
  document.getElementById('tabLobby').onclick = () => setTab('lobby');

  document.getElementById('relSynergy').onclick = () => setRelationMode('synergy');
  document.getElementById('relCounter').onclick = () => setRelationMode('counter');

  document.getElementById('liftSlider').oninput = e => {
    store.minLiftPp = Number(e.target.value);
    document.getElementById('liftReadout').textContent = `${store.minLiftPp.toFixed(1)} pp`;
  };
  document.getElementById('uncertainToggle').onchange = e => {
    store.showUncertain = e.target.checked;
    if (store.activeTab === 'orbit') computeOrbitLayout();
  };
  document.getElementById('antiToggle').onchange = e => {
    store.showAnti = e.target.checked;
    if (store.activeTab === 'orbit') computeOrbitLayout();
  };

  document.getElementById('resetViewBtn').onclick = () => {
    store.pinnedIds = [];
    store.selectedRole = 'ALL';
    renderRoleControls(() => {});
    resetCamera();
    refreshUI();
  };

  document.getElementById('themeBtn').onclick = e => {
    const dark = document.documentElement.getAttribute('data-theme') === 'dark';
    document.documentElement.setAttribute('data-theme', dark ? 'light' : 'dark');
    e.target.textContent = dark ? 'Dark' : 'Light';
    renderRoleControls(() => {});
  };

  document.getElementById('exportPngBtn').onclick = () => {
    const link = document.createElement('a');
    link.download = `aram-synergy-${store.activeTab}.png`;
    link.href = canvas.toDataURL('image/png');
    link.click();
  };

  window.addEventListener('keydown', e => {
    if (e.key === '/' && document.activeElement !== searchInput) {
      e.preventDefault();
      searchInput.focus();
    } else if (e.key === 'Escape') {
      searchDropdown.style.display = 'none';
      searchInput.blur();
    }
  });

  searchInput.addEventListener('input', () => {
    const q = searchInput.value.trim().toLowerCase();
    if (!q) {
      searchDropdown.style.display = 'none';
      return;
    }
    const hits = store.nodes.filter(n => n.name.toLowerCase().includes(q)).slice(0, 7);
    if (!hits.length) {
      searchDropdown.style.display = 'none';
      return;
    }
    searchDropdown.innerHTML = hits
      .map(
        n => `<button class="search-item" data-cid="${n.id}">
          <span>${n.name}</span><span class="muted">${n.primary_role}</span>
        </button>`,
      )
      .join('');
    searchDropdown.style.display = 'block';
    searchDropdown.querySelectorAll('.search-item').forEach(btn => {
      btn.onclick = () => {
        const cid = Number(btn.dataset.cid);
        searchInput.value = '';
        searchDropdown.style.display = 'none';
        if (store.activeTab === 'lobby') addChampionToLobby(cid, refreshUI);
        else selectChampion(cid);
      };
    });
  });

  window.addEventListener('resize', resizeCanvas);
}

function animate() {
  stepAnimation();
  draw(ctx);
  requestAnimationFrame(animate);
}

async function init() {
  const resp = await fetch('/v1/synergy-graph');
  store.graphData = await resp.json();
  store.nodes = store.graphData.nodes || [];
  store.edges = store.graphData.edges || [];
  store.counterEdges = store.graphData.counters || [];
  store.nodeById = Object.fromEntries(store.nodes.map(n => [n.id, n]));
  store.pairLookup = {};
  store.edges.forEach(e => {
    store.pairLookup[pairKey(e.source, e.target)] = e;
  });

  const patch = store.graphData.patch || '—';
  const spec = store.graphData.recommended_model || 'M3';
  const badge = store.graphData.exploratory_m3 ? `Patch ${patch} · M3 exploratory` : `Patch ${patch} · ${spec}`;
  document.getElementById('patchMeta').textContent = `${badge} · ${store.nodes.length} champs`;

  store.selectedId = store.nodes[0]?.id ?? null;
  renderRoleControls(() => {});
  resizeCanvas();
  wireCanvasEvents();
  wireToolbarEvents();
  refreshUI();
  requestAnimationFrame(animate);
}

init();
