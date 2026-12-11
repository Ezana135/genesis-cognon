/**
 * Cognon-unit fabric visual — every node is a GeneralCognon.
 * Fire = Cognons used/predicted this turn (briefing.firing_now).
 */
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const KIND_COLORS = {
  concept: 0x7eb6ff,
  abstraction: 0x8f99ab,
  cognon: 0x6ec8a0,
  cognon_composed: 0xe0a060,
  gap: 0x1a1018,
};

const FIRE = 0xffc45a;

function hashStr(s) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function seeded(n) {
  const x = Math.sin(n * 127.1 + 311.7) * 43758.5453;
  return x - Math.floor(x);
}

function organicSeed(kind, i, n, id) {
  const h = hashStr(id);
  const golden = Math.PI * (3 - Math.sqrt(5));
  const t = (i + 0.5) / Math.max(n, 1);
  const y = 1 - t * 2;
  const rad = Math.sqrt(Math.max(0, 1 - y * y));
  const theta = golden * i + seeded(h) * 0.35;
  const shell =
    kind === 'gap' ? 8.4 :
    kind === 'concept' ? 7.0 :
    kind === 'abstraction' ? 5.2 :
    3.9;
  const jitter = 0.55 + seeded(h + 3) * 0.9;
  const R = shell * jitter;
  const drift =
    kind === 'gap' ? { x: 0.2, y: -0.8, z: 1.6 } :
    kind === 'concept' ? { x: -1.4, y: 0.25, z: 0.35 } :
    kind === 'abstraction' ? { x: 1.1, y: 1.4, z: -0.9 } :
    { x: 0.1, y: -0.35, z: 0.65 };
  return new THREE.Vector3(
    drift.x + Math.cos(theta) * rad * R,
    drift.y + y * (shell * 0.55) + (seeded(h + 9) - 0.5) * 1.1,
    drift.z + Math.sin(theta) * rad * R
  );
}

function settleLayoutOnce(positions, edges) {
  const ids = [...positions.keys()];
  const idx = Object.fromEntries(ids.map((id, i) => [id, i]));
  const pts = ids.map(id => positions.get(id).clone());
  for (let iter = 0; iter < 36; iter++) {
    for (let i = 0; i < pts.length; i++) {
      for (let j = i + 1; j < pts.length; j++) {
        const a = pts[i], b = pts[j];
        const dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
        const dist = Math.sqrt(dx * dx + dy * dy + dz * dz + 0.15);
        if (dist < 1.2) {
          const push = (1.2 - dist) * 0.08;
          const ux = dx / dist, uy = dy / dist, uz = dz / dist;
          a.x += ux * push; a.y += uy * push; a.z += uz * push;
          b.x -= ux * push; b.y -= uy * push; b.z -= uz * push;
        }
      }
    }
    for (const e of edges) {
      const ia = idx[e.source], ib = idx[e.target];
      if (ia == null || ib == null) continue;
      const a = pts[ia], b = pts[ib];
      const dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
      const dist = Math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-4;
      const pull = (dist - 2.35) * 0.04;
      const ux = dx / dist, uy = dy / dist, uz = dz / dist;
      a.x += ux * pull; a.y += uy * pull; a.z += uz * pull;
      b.x -= ux * pull; b.y -= uy * pull; b.z -= uz * pull;
    }
  }
  ids.forEach((id, i) => positions.set(id, pts[i]));
}

export function createMindViz(host, opts = {}) {
  const hint = opts.hintEl || null;
  const tip = opts.tipEl || null;
  const nowEl = opts.nowEl || null;
  const summaryEl = opts.summaryEl || null;
  const countsEl = opts.countsEl || null;

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setClearColor(0x06080d, 1);
  host.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x06080d, 0.017);
  const camera = new THREE.PerspectiveCamera(58, 1, 0.05, 500);
  camera.position.set(0, 2.4, 15.5);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.target.set(0, 0.15, 0);
  controls.minDistance = 0.8;
  controls.maxDistance = 140;
  controls.enablePan = true;
  controls.zoomSpeed = 1.15;
  controls.rotateSpeed = 0.85;

  scene.add(new THREE.AmbientLight(0xb8c4d8, 0.4));
  const key = new THREE.DirectionalLight(0xfff2e0, 0.9);
  key.position.set(5, 10, 7);
  scene.add(key);
  const rim = new THREE.PointLight(0x6ec8a0, 0.5, 40);
  rim.position.set(-6, 2, -4);
  scene.add(rim);
  const fireLight = new THREE.PointLight(FIRE, 0.0, 28);
  fireLight.position.set(0, 1, 2);
  scene.add(fireLight);

  const root = new THREE.Group();
  scene.add(root);

  let nodeMeshes = new Map();
  let labelToId = new Map();
  let simNodes = [];
  let simEdges = [];
  let edgeLines = null;
  let pulseDots = [];
  let graphFingerprint = '';
  let fireBurst = 0;
  let lastFireQuery = '';

  function clearGraph() {
    while (root.children.length) {
      const o = root.children.pop();
      o.traverse?.(ch => {
        if (ch.geometry) ch.geometry.dispose();
        if (ch.material) {
          if (Array.isArray(ch.material)) ch.material.forEach(m => m.dispose());
          else {
            if (ch.material.map) ch.material.map.dispose();
            ch.material.dispose();
          }
        }
      });
    }
    nodeMeshes = new Map();
    labelToId = new Map();
    simNodes = [];
    simEdges = [];
    edgeLines = null;
    pulseDots = [];
  }

  function makeLabelSprite(text, colorHex, hole = false) {
    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 96;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.font = '600 32px "IBM Plex Sans", "Source Sans 3", system-ui, sans-serif';
    const tw = Math.min(ctx.measureText(text).width + 28, 500);
    ctx.fillStyle = hole ? 'rgba(40,12,18,0.72)' : 'rgba(8,10,14,0.55)';
    ctx.fillRect(8, 28, tw, 42);
    if (hole) {
      ctx.strokeStyle = 'rgba(255,120,110,0.55)';
      ctx.lineWidth = 2;
      ctx.strokeRect(8.5, 28.5, tw - 1, 41);
    }
    ctx.fillStyle = colorHex;
    ctx.fillText(text, 20, 58);
    const tex = new THREE.CanvasTexture(canvas);
    tex.needsUpdate = true;
    const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false, opacity: 0.94 });
    const spr = new THREE.Sprite(mat);
    spr.scale.set(2.5, 0.47, 1);
    return spr;
  }

  function resolveGraph(snap) {
    if (snap.graph && Array.isArray(snap.graph.nodes) && snap.graph.nodes.length) {
      return { nodes: snap.graph.nodes, edges: snap.graph.edges || [] };
    }
    return { nodes: [], edges: [] };
  }

  function updateEdgeGeometry() {
    if (!edgeLines) return;
    const pos = edgeLines.geometry.attributes.position.array;
    const col = edgeLines.geometry.attributes.color.array;
    let i = 0;
    for (const e of simEdges) {
      const ax = e.a.mesh.position.x, ay = e.a.mesh.position.y, az = e.a.mesh.position.z;
      const bx = e.b.mesh.position.x, by = e.b.mesh.position.y, bz = e.b.mesh.position.z;
      pos[i] = ax; pos[i + 1] = ay; pos[i + 2] = az;
      pos[i + 3] = bx; pos[i + 4] = by; pos[i + 5] = bz;
      const lit = e.lit;
      const warm = e.type === 'APPLY' || e.type === 'USES';
      const r = lit ? 1.0 : warm ? 0.85 : 0.32;
      const g = lit ? 0.72 : warm ? 0.72 : 0.52;
      const b = lit ? 0.28 : warm ? 0.35 : 0.82;
      col[i] = r; col[i + 1] = g; col[i + 2] = b;
      col[i + 3] = r * 0.75; col[i + 4] = g * 0.85; col[i + 5] = b;
      i += 6;
    }
    edgeLines.geometry.attributes.position.needsUpdate = true;
    edgeLines.geometry.attributes.color.needsUpdate = true;
    edgeLines.geometry.setDrawRange(0, simEdges.length * 2);
  }

  function frameCameraToGraph(force) {
    if (!simNodes.length) return;
    const box = new THREE.Box3();
    for (const n of simNodes) box.expandByPoint(n.mesh.position);
    const center = new THREE.Vector3();
    const size = new THREE.Vector3();
    box.getCenter(center);
    box.getSize(size);
    const radius = Math.max(size.length() * 0.55, 4);
    controls.target.copy(center);
    const fitDist = Math.min(
      controls.maxDistance * 0.85,
      Math.max(controls.minDistance + 1, radius / Math.sin((camera.fov * Math.PI) / 360) * 0.72)
    );
    if (force || !camera.userData.framedOnce) {
      const dir = new THREE.Vector3(0.55, 0.28, 1).normalize();
      camera.position.copy(center).addScaledVector(dir, fitDist);
      camera.userData.framedOnce = true;
      controls.update();
    }
  }

  function buildGraph(snap) {
    const g = resolveGraph(snap);
    const fp = JSON.stringify({
      n: g.nodes.map(n => [n.id, n.kind, n.label]),
      e: g.edges.map(e => [e.source, e.target, e.type]),
    });
    if (fp === graphFingerprint && simNodes.length) {
      applyFire(snap, false);
      return;
    }
    graphFingerprint = fp;
    clearGraph();

    const byKind = { concept: [], abstraction: [], cognon: [], gap: [] };
    for (const n of g.nodes) {
      const k = n.kind === 'gap' ? 'gap'
        : n.kind === 'concept' || n.kind === 'abstraction' ? n.kind
        : 'cognon';
      byKind[k].push(n);
    }

    const nebula = new THREE.Mesh(
      new THREE.SphereGeometry(17, 32, 32),
      new THREE.MeshBasicMaterial({
        color: 0x0b121c,
        transparent: true,
        opacity: 0.38,
        side: THREE.BackSide,
      })
    );
    root.add(nebula);

    const positions = new Map();
    for (const kind of ['concept', 'abstraction', 'cognon', 'gap']) {
      const arr = byKind[kind];
      arr.forEach((n, i) => positions.set(n.id, organicSeed(kind, i, arr.length, n.id)));
    }
    settleLayoutOnce(positions, g.edges || []);

    for (const n of g.nodes) {
      const kind = n.kind === 'gap' ? 'gap'
        : n.kind === 'concept' || n.kind === 'abstraction' ? n.kind
        : 'cognon';
      const composed = kind === 'cognon' && (
        String(n.origin || '').includes('abstraction') ||
        String(n.origin || '').includes('reused') ||
        String(n.expr || '').includes('Abs_')
      );
      const isGap = kind === 'gap' || n.unknown;
      const color = isGap ? KIND_COLORS.gap : (composed ? KIND_COLORS.cognon_composed : (KIND_COLORS[kind] || KIND_COLORS.cognon));
      const activity = Number(n.activity) || 0.45;
      const fire = Number(n.fire) || 0;
      const radius = isGap ? 0.22 : kind === 'cognon' ? 0.15 + activity * 0.1 : kind === 'abstraction' ? 0.12 : 0.11;

      let mesh;
      if (isGap) {
        // Hollow ring — absence, not a filled node.
        const geo = new THREE.TorusGeometry(radius * 1.15, radius * 0.18, 12, 28);
        const mat = new THREE.MeshStandardMaterial({
          color: 0x3a1820,
          emissive: 0xc45a4a,
          emissiveIntensity: 0.55,
          roughness: 0.45,
          metalness: 0.15,
          transparent: true,
          opacity: 0.92,
        });
        mesh = new THREE.Mesh(geo, mat);
        const voidCore = new THREE.Mesh(
          new THREE.SphereGeometry(radius * 0.55, 12, 12),
          new THREE.MeshBasicMaterial({ color: 0x050608, transparent: true, opacity: 0.85 })
        );
        voidCore.raycast = () => {};
        mesh.add(voidCore);
      } else {
        const geo = new THREE.SphereGeometry(radius, 20, 20);
        const mat = new THREE.MeshStandardMaterial({
          color,
          emissive: color,
          emissiveIntensity: 0.18 + activity * 0.5,
          roughness: 0.35,
          metalness: 0.22,
          transparent: true,
          opacity: 0.92,
        });
        mesh = new THREE.Mesh(geo, mat);
        const shell = new THREE.Mesh(
          new THREE.SphereGeometry(radius * 1.55, 16, 16),
          new THREE.MeshBasicMaterial({
            color,
            transparent: true,
            opacity: 0.07 + activity * 0.1,
            depthWrite: false,
          })
        );
        shell.raycast = () => {};
        mesh.add(shell);
      }

      const p = positions.get(n.id);
      mesh.position.copy(p);
      mesh.userData = {
        id: n.id,
        kind,
        label: n.label || n.id,
        activity,
        fire,
        baseEmissive: isGap ? 0.55 : 0.18 + activity * 0.5,
        radius,
        isGap,
        unknown: !!n.unknown,
        role: n.role || '',
        inputs: n.inputs || [],
        outputs: n.outputs || [],
        expr: n.expr || '',
      };
      root.add(mesh);
      nodeMeshes.set(n.id, mesh);
      const labKey = String(n.label || '').toLowerCase();
      if (labKey) labelToId.set(labKey, n.id);

      const pick = new THREE.Mesh(
        new THREE.SphereGeometry(Math.max(radius * 2.5, 0.38), 12, 12),
        new THREE.MeshBasicMaterial({ visible: false })
      );
      pick.userData = { id: n.id, kind, pick: true };
      mesh.add(pick);

      simNodes.push({ id: n.id, mesh, kind, isGap });
    }

    const seenLabels = new Set();
    const labelCandidates = [...g.nodes].sort((a, b) => {
      const af = (Number(a.fire) || 0) + (a.unknown ? 1.2 : 0) + (Number(a.activity) || 0);
      const bf = (Number(b.fire) || 0) + (b.unknown ? 1.2 : 0) + (Number(b.activity) || 0);
      return bf - af;
    });
    let labelsLeft = 22;
    for (const n of labelCandidates) {
      if (labelsLeft <= 0) break;
      const mesh = nodeMeshes.get(n.id);
      if (!mesh) continue;
      const lab = String(n.label || n.id).slice(0, 28);
      const key = lab.replace(/\s+/g, '').toLowerCase();
      if (seenLabels.has(key)) continue;
      if (n.kind === 'abstraction' && labelsLeft < 8) continue;
      seenLabels.add(key);
      labelsLeft -= 1;
      const isGap = n.kind === 'gap' || n.unknown;
      const spr = makeLabelSprite(
        isGap ? `? ${lab}` : lab,
        isGap ? '#ff9a8f' : n.kind === 'concept' ? '#9ec4ff' : n.kind === 'abstraction' ? '#c5cad6' : '#b6e8d0',
        isGap
      );
      spr.position.set(0, (mesh.userData.radius || 0.15) + 0.3, 0);
      spr.raycast = () => {};
      mesh.add(spr);
    }

    const idToSim = Object.fromEntries(simNodes.map(s => [s.id, s]));
    for (const e of g.edges) {
      if (idToSim[e.source] && idToSim[e.target]) {
        simEdges.push({
          source: e.source,
          target: e.target,
          type: e.type || 'LINK',
          a: idToSim[e.source],
          b: idToSim[e.target],
          lit: false,
        });
      }
    }

    const segs = Math.max(simEdges.length * 2, 1);
    const positionsArr = new Float32Array(segs * 3);
    const colorsArr = new Float32Array(segs * 3);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positionsArr, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colorsArr, 3));
    edgeLines = new THREE.LineSegments(
      geo,
      new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        opacity: 0.72,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      })
    );
    root.add(edgeLines);
    updateEdgeGeometry();

    for (let i = 0; i < Math.min(simEdges.length, 56); i++) {
      const e = simEdges[i];
      const col = e.type === 'APPLY' || e.type === 'USES' ? 0xe8d27a : 0x6ea8ff;
      const dot = new THREE.Mesh(
        new THREE.SphereGeometry(0.045, 8, 8),
        new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.9 })
      );
      root.add(dot);
      pulseDots.push({
        mesh: dot,
        edge: e,
        t: seeded(hashStr(e.source + e.target) + i),
        speed: 0.18 + seeded(i + 3) * 0.35,
      });
    }

    const nGap = byKind.gap.length;
    const nFire = g.nodes.filter(n => (Number(n.fire) || 0) > 0.15).length;
    if (hint) {
      hint.textContent = `${g.nodes.length} lit points · ${g.edges.length} links · ${nGap} gap${nGap === 1 ? '' : 's'} · ${nFire} firing · drag / scroll`;
    }
    frameCameraToGraph(false);
    applyFire(snap, true);
  }

  function applyFire(snap, forceBurst) {
    const brief = snap.briefing || {};
    const act = brief.activation || {};
    const top = act.activation_top || [];
    const fireMap = new Map();
    for (const pair of top) {
      if (Array.isArray(pair) && pair.length >= 2) fireMap.set(String(pair[0]).toLowerCase(), Number(pair[1]) || 0);
    }
    const firedIds = new Set();
    // Cognon-as-unit: prefer exact Cognon ids from this turn.
    const unitFire = brief.firing_now || snap.graph?.firing_now || [];
    if (Array.isArray(unitFire) && unitFire.length) {
      for (const cid of unitFire) {
        const id = String(cid);
        firedIds.add(id);
        const mesh = nodeMeshes.get(id);
        if (!mesh) continue;
        mesh.userData.fire = 1;
        mesh.userData.activity = 1;
        mesh.userData.baseEmissive = 1.05;
        if (mesh.material && mesh.material.emissive) {
          mesh.material.emissive.setHex(FIRE);
          mesh.material.emissiveIntensity = 1.05;
        }
      }
    } else {
      for (const [lab, strength] of fireMap) {
        const id = labelToId.get(lab);
        if (!id) continue;
        firedIds.add(id);
        const mesh = nodeMeshes.get(id);
        if (!mesh || mesh.userData.isGap) continue;
        mesh.userData.fire = strength;
        mesh.userData.activity = Math.max(mesh.userData.activity || 0.4, 0.4 + strength * 0.6);
        mesh.userData.baseEmissive = 0.25 + strength * 0.9;
        if (mesh.material && mesh.material.emissive) {
          mesh.material.emissive.setHex(strength > 0.35 ? FIRE : (KIND_COLORS[mesh.userData.kind] || KIND_COLORS.concept));
          mesh.material.emissiveIntensity = mesh.userData.baseEmissive;
        }
      }
    }
    // Dim non-fired units slightly so fire reads.
    for (const mesh of nodeMeshes.values()) {
      if (mesh.userData.isGap) continue;
      if (firedIds.has(mesh.userData.id)) continue;
      if (mesh.userData.fire > 0.05) {
        mesh.userData.fire *= 0.82;
        continue;
      }
      if (mesh.material && mesh.material.emissive && (fireMap.size || unitFire.length)) {
        mesh.material.emissiveIntensity = Math.min(mesh.userData.baseEmissive, 0.22);
      }
    }
    for (const e of simEdges) {
      e.lit = firedIds.has(e.source) || firedIds.has(e.target);
      if (e.lit && e.type !== 'APPLY' && e.type !== 'USES') {
        // travelers already exist; boost speed via flag on pulseDots
      }
    }
    for (const p of pulseDots) {
      if (p.edge.lit) {
        p.speed = Math.max(p.speed, 0.55);
        p.mesh.material.color.setHex(FIRE);
        p.mesh.material.opacity = 1;
      }
    }
    updateEdgeGeometry();

    const q = String(act.query || unitFire.join(',') || '');
    if (forceBurst || (q && q !== lastFireQuery && (fireMap.size || unitFire.length || act.unknown))) {
      fireBurst = 1.0;
      lastFireQuery = q;
      fireLight.intensity = 1.4;
    }

    if (nowEl) nowEl.textContent = brief.now || 'Listening';
    if (summaryEl) summaryEl.textContent = brief.summary || '';
    if (countsEl) {
      const c = brief.counts || {};
      const cognonUnits = snap.architecture === 'cognon_units' || (snap.graph && snap.graph.layout === 'cognon_units');
      if (cognonUnits) {
        countsEl.textContent = [
          `${c.cognons || 0} Cognon units`,
          `${(brief.firing_now || []).length} firing`,
          `${(snap.graph && snap.graph.edges || []).length} links`,
        ].join(' · ');
      } else {
        const gaps = (brief.gaps || []).length;
        countsEl.textContent = [
          `${c.concepts || 0} concepts`,
          `${c.relations || 0} relations`,
          `${c.cognons || 0} laws`,
          gaps ? `${gaps} open gaps` : null,
        ].filter(Boolean).join(' · ');
      }
    }
  }

  function onResize() {
    const w = host.clientWidth, h = host.clientHeight;
    if (w < 2 || h < 2) return;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
  }
  window.addEventListener('resize', onResize);
  new ResizeObserver(onResize).observe(host);

  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  renderer.domElement.addEventListener('pointerdown', (ev) => {
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);
    const hits = raycaster.intersectObjects([...nodeMeshes.values()], true);
    let id = null;
    for (const h of hits) {
      let o = h.object;
      while (o) {
        if (o.userData && o.userData.id) { id = o.userData.id; break; }
        o = o.parent;
      }
      if (id) break;
    }
    if (!tip) return;
    if (!id) { tip.hidden = true; return; }
    const mesh = nodeMeshes.get(id);
    const ud = mesh?.userData || {};
    tip.hidden = false;
    const esc = (s) => String(s || '').replace(/[<>&]/g, ch => ({ '<': '&lt;', '>': '&gt;', '&': '&amp;' }[ch]));
    const ports = [
      (ud.inputs && ud.inputs.length) ? `in ${ud.inputs.join(', ')}` : null,
      (ud.outputs && ud.outputs.length) ? `out ${ud.outputs.join(', ')}` : null,
    ].filter(Boolean).join(' · ');
    tip.innerHTML =
      `<div class="k">${ud.isGap || ud.unknown ? 'hypothesis Cognon' : 'Cognon unit'}</div>` +
      `<div class="t">${esc(ud.label || id)}</div>` +
      `<div class="d">${esc(id)}${ud.role ? ' · ' + esc(ud.role) : ''}` +
      `${ports ? '<br>' + esc(ports) : ''}` +
      `<br>${ud.fire > 0.1 ? `Firing now · ${Number(ud.fire).toFixed(2)}` : 'Quiet — teach/ask to run this unit.'}</div>`;
  });

  renderer.domElement.addEventListener('dblclick', () => {
    camera.userData.framedOnce = false;
    frameCameraToGraph(true);
  });

  let t0 = performance.now();
  function tick(now) {
    const dt = Math.min(0.05, (now - t0) / 1000 || 0.016);
    t0 = now;
    const t = now * 0.001;
    if (fireBurst > 0) {
      fireBurst = Math.max(0, fireBurst - dt * 0.55);
      fireLight.intensity = 0.25 + fireBurst * 1.2;
    }
    for (const mesh of nodeMeshes.values()) {
      const act = mesh.userData.activity || 0.4;
      const fire = mesh.userData.fire || 0;
      const pulse = 0.88 + 0.12 * Math.sin(t * (1.1 + act * 0.6 + fire * 2) + mesh.position.x);
      if (mesh.material && mesh.material.emissiveIntensity != null) {
        const boost = fire > 0.15 ? 1 + fireBurst * 0.8 * fire : 1;
        mesh.material.emissiveIntensity = mesh.userData.baseEmissive * pulse * boost;
      }
      if (mesh.userData.isGap) {
        mesh.rotation.x = t * 0.35;
        mesh.rotation.y = t * 0.55;
      }
    }
    for (const p of pulseDots) {
      const spd = p.edge.lit ? p.speed * (1.6 + fireBurst) : p.speed;
      p.t = (p.t + spd * dt) % 1;
      const a = p.edge.a.mesh.position;
      const b = p.edge.b.mesh.position;
      const u = p.t;
      const mx = (a.x + b.x) * 0.5, my = (a.y + b.y) * 0.5 + 0.35, mz = (a.z + b.z) * 0.5;
      p.mesh.position.set(
        (1 - u) * (1 - u) * a.x + 2 * (1 - u) * u * mx + u * u * b.x,
        (1 - u) * (1 - u) * a.y + 2 * (1 - u) * u * my + u * u * b.y,
        (1 - u) * (1 - u) * a.z + 2 * (1 - u) * u * mz + u * u * b.z
      );
    }
    controls.update();
    renderer.render(scene, camera);
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
  onResize();

  return {
    apply(snap) {
      if (!snap) return;
      buildGraph(snap);
      onResize();
    },
    resize: onResize,
  };
}

// Boot when DOM is ready; conversation.js calls window.MindViz.apply
(function boot() {
  const host = document.getElementById('view3d');
  if (!host) return;
  const viz = createMindViz(host, {
    hintEl: document.getElementById('mapHint'),
    tipEl: document.getElementById('nodeTip'),
    nowEl: document.getElementById('briefNow'),
    summaryEl: document.getElementById('briefSummary'),
    countsEl: document.getElementById('briefCounts'),
  });
  window.MindViz = viz;
})();
