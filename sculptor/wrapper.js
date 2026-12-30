// The validator requires the model centred in a unit cube and limits its weight. This wrapper bakes every static mesh into
// one mesh per material (same picture, fewer draw calls, exact bounds), then centres the result and scales it uniformly.
// An object that the photo looks down on leans towards the front, a low one by that angle: see `leaned` in pipeline.py.
// Single triangles with an invalid number are left out: one would spoil the bounds, and the model would stay unscaled. A model that loses more than
// a few of its points this way is refused, so that its mistake gets corrected.
// Only a model that is too heavy is made lighter: repeated parts become instances, dense meshes lose vertices, see-through parts in the same
// material become one mesh, and the largest textures are halved.
export default function generate(THREE) {
  const MOST_VERTICES = 240000, MOST_TEXTURE = 4194304, MOST_DRAWS = 200;
  const scene = new THREE.Group();
  {
  // ---- generated model ----
__MODEL__
  // ---- end of generated model ----
  scene.add(buildModel(THREE));
  }
  // Notes that a model leaves on parts and materials would be copied with them, and the renderer forbids what copying a texture among them needs.
  scene.traverse((o) => {
    o.userData = {};
    for (const m of [].concat(o.material || [])) { m.userData = {}; for (const k of ['onBeforeCompile', 'customProgramCacheKey']) if (typeof m[k] !== 'function') delete m[k]; }
  });
  // The proportions belong into the parts: a group that holds a good part of the object must not be stretched along one axis.
  {
    const held = new Map(), points = (o) => { let n = o.isMesh && o.geometry.getAttribute('position') ? o.geometry.getAttribute('position').count * (o.isInstancedMesh ? o.count : 1) : 0; for (const c of o.children) n += points(c); held.set(o, n); return n; };
    const all = points(scene);
    scene.traverse((o) => {
      const s = [o.scale.x, o.scale.y, o.scale.z].map(Math.abs), most = Math.max(...s);
      if (o.children.length && held.get(o) * 3 >= all && most - Math.min(...s) > 0.01 * most) throw new Error(`A group that holds ${Math.round(100 * held.get(o) / all)} percent of the object is scaled by ${s.map((v) => +v.toFixed(3)).join(', ')}. Scale groups evenly only, and put the proportions into the sizes and places of the parts`);
    });
  }
  // Parts with an invalid number are left out further down. If that is more than a crumb, the model has to correct its mistake instead.
  {
    const lost = []; let all = 0, bad = 0;
    scene.updateMatrixWorld(true);
    scene.traverse((o) => {
      const p = o.isMesh && o.geometry.getAttribute('position'); if (!p) return;
      let n = o.matrixWorld.elements.every(Number.isFinite) ? 0 : p.count;
      if (!n) for (let i = 0; i < p.count; i++) if (!Number.isFinite(p.getX(i) + p.getY(i) + p.getZ(i))) n++;
      all += p.count; bad += n;
      if (n) lost.push(`${n} of the ${p.count} points of a ${o.geometry.type}, colour #${[].concat(o.material)[0]?.color?.getHexString()}`);
    });
    if (bad * 200 >= all && bad) throw new Error(`${lost.length} meshes have points whose coordinates are not finite numbers, so these parts cannot be seen: ${lost.slice(0, 5).join('; ')}. Look for a root or a fractional power of a negative number, a division by zero, or a value that is undefined`);
  }
  const V = () => new THREE.Vector3();
  const finite = (a, from, n) => { let s = 0; for (let k = 0; k < n; k++) s += a[from + k]; return Number.isFinite(s); };
  const corners = (g) => { if (g.index) return new Uint32Array(g.index.array); const idx = new Uint32Array(g.getAttribute('position').count); for (let i = 0; i < idx.length; i++) idx[i] = i; return idx; };
  const indexed = (g, idx) => g.setIndex(new THREE.BufferAttribute(idx, 1));
  const values = (at) => { if (at.array instanceof Float32Array && !at.normalized && at.array.length === at.count * at.itemSize) return at.array; const out = new Float32Array(at.count * at.itemSize); for (let i = 0; i < out.length; i++) out[i] = at.getComponent(Math.floor(i / at.itemSize), i % at.itemSize); return out; };
  const flipped = (g) => { const idx = corners(g); for (let i = 0; i + 2 < idx.length; i += 3) { const t = idx[i + 1]; idx[i + 1] = idx[i + 2]; idx[i + 2] = t; } return indexed(g, idx); };
  // For every point the first point with the same three whole numbers.
  const firsts = (x, y, z, first) => {
    let size = 64;
    while (size < 2 * x.length) size *= 2;
    const table = new Int32Array(size).fill(-1);
    for (let i = 0; i < x.length; i++) {
      let h = Math.imul(x[i], 73856093) ^ Math.imul(y[i], 19349663) ^ Math.imul(z[i], 83492791);
      h = Math.imul(h ^ (h >>> 15), 741103597); h = (h ^ (h >>> 13)) & (size - 1);
      while (table[h] >= 0 && (x[table[h]] !== x[i] || y[table[h]] !== y[i] || z[table[h]] !== z[i])) h = (h + 1) & (size - 1);
      if (table[h] < 0) table[h] = i;
      first[i] = table[h];
    }
  };
  const sound = (g) => {
    const p = g.getAttribute('position'), a = p.array, bad = new Set();
    for (let i = 0; i < p.count; i++) if (!finite(a, i * 3, 3)) bad.add(i);
    if (!bad.size) return g;
    let ok = 0;
    while (ok < p.count && bad.has(ok)) ok++;
    if (ok === p.count) return null;
    bad.forEach((i) => { for (let k = 0; k < 3; k++) a[i * 3 + k] = a[ok * 3 + k]; });
    const old = corners(g), kept = [];
    for (let i = 0; i < old.length; i += 3) if (![0, 1, 2].some((k) => bad.has(old[i + k]))) kept.push(old[i], old[i + 1], old[i + 2]);
    g.setIndex(kept);
    if (!finite(g.getAttribute('normal').array, 0, p.count * 3)) g.computeVertexNormals();
    return kept.length ? g : null;
  };
  // Keeps one point per small cell, with one vertex for each direction the surface faces there: edges stay closed and sharp.
  // `count` tells how many vertices a strength would leave, `build` makes the lighter mesh.
  const thinner = (g) => {
    const p = g.getAttribute('position'), n = g.getAttribute('normal'), total = p.count, as = () => ({ count: () => total, build: () => g });
    if (total < 60 || !n) return as();
    const P = values(p), N = values(n), idx = corners(g), a = V(), b = V(), c = V(), low = [Infinity, Infinity, Infinity], ints = () => new Int32Array(total);
    let area = 0;
    for (let i = 0; i + 2 < idx.length; i += 3) { const s = b.fromArray(P, idx[i + 1] * 3).sub(a.fromArray(P, idx[i] * 3)).cross(c.fromArray(P, idx[i + 2] * 3).sub(a)).length() / 2; if (s < Infinity) area += s; }
    const spacing = Math.sqrt(area / total), x = ints(), y = ints(), z = ints(), way = ints(), spot = ints(), first = ints();
    if (!(spacing > 0)) return as();
    for (let i = 0; i < total; i++) {
      for (let k = 0; k < 3; k++) if (P[i * 3 + k] < low[k]) low[k] = P[i * 3 + k];
      way[i] = Math.round(N[i * 3] * 3) * 49 + Math.round(N[i * 3 + 1] * 3) * 7 + Math.round(N[i * 3 + 2] * 3);
    }
    const count = (strength) => {
      const cell = spacing * strength;
      for (let i = 0; i < total; i++) { x[i] = Math.round((P[i * 3] - low[0]) / cell); y[i] = Math.round((P[i * 3 + 1] - low[1]) / cell); z[i] = Math.round((P[i * 3 + 2] - low[2]) / cell); }
      firsts(x, y, z, spot); firsts(spot, way, way, first);
      let kept = 0;
      for (let i = 0; i < total; i++) if (first[i] === i) kept++;
      return kept;
    };
    const build = (strength) => {
      const kept = new Int32Array(count(strength)), to = ints(), out = new Uint32Array(idx.length);
      let next = 0, end = 0;
      for (let i = 0; i < total; i++) if (first[i] === i) { kept[next] = i; to[i] = next++; }
      for (let t = 0; t + 2 < idx.length; t += 3) {
        const i = first[idx[t]], j = first[idx[t + 1]], k = first[idx[t + 2]];
        if (i === j || j === k || k === i) continue;
        // Moving corners can turn a small triangle over; the surface's own direction tells.
        a.fromArray(P, spot[i] * 3); b.fromArray(P, spot[j] * 3).sub(a).cross(c.fromArray(P, spot[k] * 3).sub(a));
        const side = b.x * (N[i * 3] + N[j * 3] + N[k * 3]) + b.y * (N[i * 3 + 1] + N[j * 3 + 1] + N[k * 3 + 1]) + b.z * (N[i * 3 + 2] + N[j * 3 + 2] + N[k * 3 + 2]);
        if (!(side !== 0)) continue;
        out[end++] = to[i]; out[end++] = to[side < 0 ? k : j]; out[end++] = to[side < 0 ? j : k];
      }
      if (!end) return g;
      const light = new THREE.BufferGeometry();
      for (const name of ['position', 'normal', 'uv', 'color']) {
        const old = g.getAttribute(name); if (!old) continue;
        const from = values(old), size = old.itemSize, data = new Float32Array(kept.length * size);
        for (let j = 0; j < kept.length; j++) { const i = name === 'position' ? spot[kept[j]] : kept[j]; for (let k = 0; k < size; k++) data[j * size + k] = from[i * size + k]; }
        light.setAttribute(name, new THREE.BufferAttribute(data, size));
      }
      return indexed(light, out.slice(0, end));
    };
    return { count, build };
  };
  // Groups of meshes that show the same shape in the same material: each can become one instanced mesh. Mirrored copies get a mirrored shape.
  const repeated = (meshes, material) => {
    const seen = new Map(), same = new Map(), mirror = new THREE.Matrix4().makeScale(-1, 1, 1);
    const lists = (g) => [...Object.entries(g.attributes), ...(g.index ? [['index', g.index]] : [])];
    // Only meshes that are equal in everything count as the same: points, triangles, normals, texture places and colours. A sum finds the candidates, then every number is compared.
    const equal = (g, h) => g === h || (lists(g).length === lists(h).length && lists(g).every(([name, x]) => { const y = name === 'index' ? h.index : h.getAttribute(name), a = x.array, b = y?.array; return b && x.itemSize === y.itemSize && x.normalized === y.normalized && a.length === b.length && a.every((v, i) => v === b[i]); }));
    const shape = (g) => {
      if (seen.has(g)) return seen.get(g);
      let key = `${g.index ? g.index.count : 0}`;
      for (const [name, { array: a }] of lists(g)) {
        let h = a.length;
        for (let i = 0; i < a.length; i++) h = (Math.imul(h, 31) + Math.round(a[i] * 1e6)) | 0;
        key += ` ${name} ${h}`;
      }
      seen.set(g, key);
      return key;
    };
    meshes.forEach((m) => {
      const key = `${shape(m.geometry)} ${m.matrixWorld.determinant() < 0}`;
      if (!same.has(key)) same.set(key, []);
      const list = same.get(key).find((l) => equal(l[0].geometry, m.geometry));
      if (list) list.push(m); else same.get(key).push([m]);
    });
    return [...same.values()].flat().map((list) => ({ list, material, saved: (list.length - 1) * list[0].geometry.getAttribute('position').count, instance() {
      const mirrored = list[0].matrixWorld.determinant() < 0, g = list[0].geometry.clone(), good = ready(mirrored ? flipped(g.applyMatrix4(mirror)) : g, material);
      if (!good) return;
      const copies = new THREE.InstancedMesh(good, material, list.length);
      list.forEach((m, i) => copies.setMatrixAt(i, mirrored ? m.matrixWorld.clone().multiply(mirror) : m.matrixWorld));
      out.add(copies);
    } }));
  };
  // A mesh with several materials becomes one mesh for each of them, holding only the points it uses.
  const pieces = (o) => {
    if (!Array.isArray(o.material)) return [o];
    const g = o.geometry, idx = corners(g), parts = new Map();
    if (!g.getAttribute('normal')) g.computeVertexNormals();
    for (const { start, count, materialIndex } of g.groups.length ? g.groups : [{ start: 0, count: idx.length }]) {
      const m = o.material[materialIndex || 0];
      if (!m) continue;
      if (!parts.has(m)) parts.set(m, []);
      for (let i = start; i < Math.min(idx.length, start + count); i++) parts.get(m).push(idx[i]);
    }
    return [...parts].filter(([, list]) => list.length).map(([m, list]) => {
      const to = new Map(), part = new THREE.BufferGeometry();
      list.forEach((i) => { if (!to.has(i)) to.set(i, to.size); });
      for (const [name, old] of Object.entries(g.attributes)) {
        const k = old.itemSize, data = new Float32Array(to.size * k);
        to.forEach((j, i) => { for (let c = 0; c < k; c++) data[j * k + c] = old.getComponent(i, c); });
        part.setAttribute(name, new THREE.BufferAttribute(data, k));
      }
      part.setIndex(list.map((i) => to.get(i)));
      const mesh = new THREE.Mesh(part, m);
      mesh.matrixWorld.copy(o.matrixWorld);
      mesh.renderOrder = o.renderOrder;
      return mesh;
    });
  };
  // Colours that are not numbers would be drawn black. A few get the mean of the others; when most are invalid, the code that
  // computes them is wrong, and the report lets the repair step correct it.
  const tinted = (g) => {
    const c = g.getAttribute('color'), uv = g.getAttribute('uv');
    if (uv && !finite(uv.array, 0, uv.array.length)) for (let i = 0; i < uv.array.length; i++) if (!Number.isFinite(uv.array[i])) uv.array[i] = 0;
    if (!c || finite(c.array, 0, c.array.length)) return g;
    const k = c.itemSize, sum = [0, 0, 0, 0], bad = [];
    for (let i = 0; i < c.count; i++) if (finite(c.array, i * k, k)) for (let j = 0; j < k; j++) sum[j] += c.array[i * k + j]; else bad.push(i);
    if (bad.length * 2 > c.count) throw new Error(`The vertex colours of a mesh with ${c.count} points are not numbers (NaN). Correct how they are computed`);
    bad.forEach((i) => { for (let j = 0; j < k; j++) c.array[i * k + j] = sum[j] / (c.count - bad.length); });
    return g;
  };
  // A shape with painted colours in a plain white material that would hide them: the usual cause is a forgotten material.
  const dressed = (m, g) => {
    if (!g.getAttribute('color') || m.vertexColors || m.map || !m.color || Math.min(m.color.r, m.color.g, m.color.b) < 0.8) return m;
    if (!coloured.has(m)) { const c = m.clone(); c.vertexColors = true; coloured.set(m, c); }
    return coloured.get(m);
  };
  // Each triangle's winding must agree with its normals; the renderer would light it from the wrong side otherwise.
  const agreeing = (g) => {
    const p = values(g.getAttribute('position')), n = values(g.getAttribute('normal')), idx = corners(g), a = V(), b = V(), c = V();
    let turned = 0;
    for (let t = 0; t + 2 < idx.length; t += 3) {
      const [i, j, k] = [idx[t] * 3, idx[t + 1] * 3, idx[t + 2] * 3];
      a.fromArray(p, i); b.fromArray(p, j).sub(a).cross(c.fromArray(p, k).sub(a));
      if (b.x * (n[i] + n[j] + n[k]) + b.y * (n[i + 1] + n[j + 1] + n[k + 1]) + b.z * (n[i + 2] + n[j + 2] + n[k + 2]) < 0) { const s = idx[t + 1]; idx[t + 1] = idx[t + 2]; idx[t + 2] = s; turned++; }
    }
    return turned ? indexed(g, idx) : g;
  };
  // One geometry out of many. Where only some of them have vertex colours, the others stay white.
  const joined = (parts) => {
    const corner = (g) => g.index || g.getAttribute('position'), points = parts.reduce((s, g) => s + weight(g), 0), ends = parts.reduce((s, g) => s + corner(g).count, 0);
    const P = new Float32Array(points * 3), N = new Float32Array(points * 3), U = new Float32Array(points * 2), I = new Uint32Array(ends), v = V();
    const tint = parts.reduce((s, g) => Math.max(s, Math.min(4, g.getAttribute('color')?.itemSize || 0)), 0);  // numbers per vertex colour; a fourth one is opacity
    const C = tint ? new Float32Array(points * tint).fill(1) : null;
    let base = 0, end = 0;
    for (const g of parts) {
      const p = g.getAttribute('position'), n = g.getAttribute('normal'), uv = g.getAttribute('uv'), c = g.getAttribute('color');
      for (let i = 0, a = base * 3; i < p.count; i++, a += 3) {
        v.fromBufferAttribute(p, i).toArray(P, a);
        v.fromBufferAttribute(n, i).normalize().toArray(N, a);
        if (uv) { U[(base + i) * 2] = uv.getX(i); U[(base + i) * 2 + 1] = uv.getY(i); }
        if (c) for (let k = 0; k < Math.min(tint, c.itemSize); k++) C[(base + i) * tint + k] = c.getComponent(i, k);
      }
      const whole = corner(g).count - (corner(g).count % 3);
      for (let i = 0; i < whole; i++) I[end++] = base + (g.index ? g.index.array[i] : i);
      base += p.count;
    }
    const all = new THREE.BufferGeometry();
    all.setAttribute('position', new THREE.BufferAttribute(P, 3)); all.setAttribute('normal', new THREE.BufferAttribute(N, 3)); all.setAttribute('uv', new THREE.BufferAttribute(U, 2));
    if (C) all.setAttribute('color', new THREE.BufferAttribute(C, tint));
    return indexed(all, end === ends ? I : I.slice(0, end));
  };
  const ready = (g, material) => {
    if (!g.getAttribute('normal')) g.computeVertexNormals();
    return sound(tinted(material.side === THREE.BackSide ? g : agreeing(g)));
  };
  const out = new THREE.Group(), groups = new Map(), coloured = new Map(), weight = (g) => g.getAttribute('position').count;
  scene.rotation.x = __LEAN__ * Math.PI / 180;  // an object that the photo looks down on leans towards the front
  scene.updateMatrixWorld(true);
  scene.traverseVisible((o) => {  // what is hidden must not count for the size either
    if (o.isInstancedMesh || o.isLine || o.isPoints) {
      const copy = o.clone(false);
      copy.matrix.copy(o.matrixWorld);
      copy.matrix.decompose(copy.position, copy.quaternion, copy.scale);
      if (o.isInstancedMesh) {
        const m = copy.instanceMatrix.array, geometry = ready(o.geometry.clone(), o.material);
        let ok = 0;
        while (ok < m.length && !finite(m, ok, 16)) ok += 16;
        if (!geometry || ok >= m.length) return;
        for (let i = 0; i < m.length; i += 16) if (!finite(m, i, 16)) for (let k = 0; k < 16; k++) m[i + k] = m[ok + k];
        copy.geometry = geometry;
        copy.boundingBox = copy.boundingSphere = geometry.boundingBox = geometry.boundingSphere = null;  // the code may have measured them before it moved things
        // Three.js measures the box of an already turned box, which is too large, so the turn of the whole goes into the places of the single parts.
        if (o.matrixWorld.determinant() > 0) {
          const one = new THREE.Matrix4();
          for (let i = 0; i * 16 < m.length; i++) one.fromArray(m, i * 16).premultiply(o.matrixWorld).toArray(m, i * 16);
          copy.position.set(0, 0, 0); copy.quaternion.identity(); copy.scale.set(1, 1, 1); copy.updateMatrix();
        }
      }
      out.add(copy);
    } else if (o.isMesh && o.geometry.getAttribute('position') && o.geometry.getAttribute('position').count) {
      for (const mesh of pieces(o)) {
        const m = dressed(mesh.material, mesh.geometry);
        if (!groups.has(m)) groups.set(m, []);
        groups.get(m).push(mesh);
      }
    }
  });
  let excess = -MOST_VERTICES;
  out.children.forEach((o) => { excess += weight(o.geometry); });
  groups.forEach((meshes) => meshes.forEach((m) => { excess += weight(m.geometry); }));
  if (excess > 0) {
    const all = [];
    groups.forEach((meshes, material) => { if (!material.transparent) all.push(...repeated(meshes, material)); });
    all.sort((a, b) => b.saved - a.saved);
    for (const { list, material, saved, instance } of all.slice(0, 80)) {
      if (excess <= 0 || saved < 200) break;
      if (!list.every((m) => finite(m.matrixWorld.elements, 0, 16))) continue;
      const gone = new Set(list);
      instance();
      groups.set(material, groups.get(material).filter((m) => !gone.has(m)));
      excess -= saved;
    }
  }
  const places = new Map();
  // Thin the static meshes, no more than the limit asks for: counting finds the strength, then each lighter mesh is built once.
  const light = new Map();
  if (excess > 0) {
    const all = [...groups.values()].flat(), heavy = all.reduce((s, m) => s + weight(m.geometry), 0), allowed = Math.max(heavy - excess, heavy / 9), makers = new Map();
    for (const { geometry: g } of all) { if (!g.getAttribute('normal')) g.computeVertexNormals(); if (makers.has(g)) makers.get(g).uses++; else makers.set(g, { ...thinner(g), uses: 1 }); }
    const count = (strength) => { let s = 0; makers.forEach((m) => { s += m.uses * m.count(strength); }); return s; };
    let low = 0, high = 0.8 * Math.sqrt(heavy / allowed), now = count(high);
    for (let i = 0; i < 14 && now > allowed; i++) { low = high; high *= Math.max(1.05 + 0.03 * i, 1.04 * Math.pow(now / allowed, 0.8)); now = count(high); }
    for (let i = 0; i < 3 && low > 0 && now < 0.985 * allowed; i++) { const middle = (low + high) / 2, n = count(middle); if (n > allowed) low = middle; else { high = middle; now = n; } }
    makers.forEach((m, g) => light.set(g, m.build(high)));
  }
  // See-through meshes stay separate as long as the limit on draw calls allows it. Beyond it, those in the same material become one, the most numerous
  // first, drawn from the back to the front.
  const packed = new Set(), clear = [...groups].filter(([m]) => m.transparent).sort((a, b) => b[1].length - a[1].length), spot = (o) => V().setFromMatrixPosition(o.matrixWorld);
  let draws = out.children.length + groups.size + clear.reduce((n, [, meshes]) => n + meshes.length - 1, 0);
  for (const [material, meshes] of clear) if (draws > MOST_DRAWS) { packed.add(material); draws -= meshes.length - 1; meshes.sort((a, b) => a.renderOrder - b.renderOrder || spot(a).z - spot(b).z); }
  groups.forEach((meshes, material) => {
    const batches = material.transparent && !packed.has(material) ? meshes.map((m) => [m]) : [meshes];
    for (const batch of batches) {
      const list = batch.map((mesh) => {
        const g = (light.get(mesh.geometry) || mesh.geometry).clone();
        if (!g.getAttribute('normal')) g.computeVertexNormals();
        g.applyMatrix4(mesh.matrixWorld);
        return ready(mesh.matrixWorld.determinant() < 0 ? flipped(g) : g, material);
      }).filter(Boolean);
      if (!list.length) continue;
      const whole = new THREE.Mesh(joined(list), material);
      // See-through meshes keep the place and the order in which the renderer sorts them.
      if (material.transparent) { whole.renderOrder = batch[0].renderOrder; places.set(whole, batch.reduce((v, m) => v.add(spot(m)), V()).divideScalar(batch.length)); }
      out.add(whole);
    }
  });
  const textures = new Set();
  out.traverse((o) => { if (o.material) for (const v of Object.values(o.material)) if (v && v.isDataTexture && v.image.data) textures.add(v); });
  const size = (t) => t.image.data.byteLength, total = () => [...textures].reduce((s, t) => s + size(t), 0);
  while (total() > MOST_TEXTURE) {
    const t = [...textures].sort((a, b) => size(b) - size(a))[0], { data, width, height } = t.image, n = data.length / (width * height);
    if (width < 32 || height < 32 || !Number.isInteger(n)) break;
    const w = width >> 1, h = height >> 1, half = data instanceof Float32Array ? new Float32Array(w * h * n) : new Uint8Array(w * h * n);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let k = 0; k < n; k++) {
      const at = (i, j) => data[((y * 2 + j) * width + x * 2 + i) * n + k];
      half[(y * w + x) * n + k] = (at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1)) / 4;
    }
    t.image = { data: half, width: w, height: h };
  }
  // A curve through two equal points can shoot far out, and one such point would shrink everything else to a speck: its triangles go.
  const solid = out.children.filter((o) => o.isMesh && !o.isInstancedMesh), every = Math.max(1, Math.floor(solid.reduce((n, o) => n + weight(o.geometry), 0) / 30000));
  const ends = [0, 1, 2].map((k) => {
    const list = [];
    for (const o of solid) { const a = o.geometry.getAttribute('position').array; for (let i = k; i < a.length; i += 3 * every) list.push(a[i]); }
    list.sort((a, b) => a - b);
    return list.length ? [list[Math.floor(list.length * 0.05)], list[Math.floor(list.length * 0.95)]] : [0, 0];
  });
  const usual = Math.max(...ends.map(([a, b]) => b - a)), whole = new THREE.Box3().setFromObject(out).getSize(new THREE.Vector3());
  if (usual > 0 && Math.max(whole.x, whole.y, whole.z) > 40 * usual) for (const o of solid) {
    const g = o.geometry, a = g.getAttribute('position').array, idx = corners(g), near = (i) => [0, 1, 2].every((k) => a[i * 3 + k] > ends[k][0] - 5 * usual && a[i * 3 + k] < ends[k][1] + 5 * usual), kept = [];
    for (let i = 0; i + 2 < idx.length; i += 3) if (near(idx[i]) && near(idx[i + 1]) && near(idx[i + 2])) kept.push(idx[i], idx[i + 1], idx[i + 2]);
    if (kept.length === idx.length) continue;
    const used = new Set(kept), first = kept[0] * 3;
    for (let i = 0; i < a.length / 3; i++) if (!used.has(i)) for (let k = 0; k < 3; k++) a[i * 3 + k] = kept.length ? a[first + k] : (ends[k][0] + ends[k][1]) / 2;  // unused points still count for the size
    g.setIndex(kept); g.boundingBox = null; g.boundingSphere = null;  // measured before
  }
  places.forEach((at, o) => { if ([at.x, at.y, at.z].every(Number.isFinite)) { o.geometry.translate(-at.x, -at.y, -at.z); o.position.copy(at); } });
  const box = new THREE.Box3().setFromObject(out), span = box.getSize(new THREE.Vector3());
  // A surface seen from behind would be a hole in the picture, so everything opaque is drawn from both sides.
  const sided = new Map();
  out.children.forEach((o) => {
    if (!o.isMesh || Array.isArray(o.material) || o.material.transparent || o.material.side !== THREE.FrontSide) return;
    if (!sided.has(o.material)) { const m = o.material.clone(); m.side = THREE.DoubleSide; sided.set(o.material, m); }
    o.material = sided.get(o.material);
  });
  const extent = Math.max(span.x, span.y, span.z), center = box.getCenter(new THREE.Vector3());
  if (extent > 0 && Number.isFinite(extent)) {
    const s = 0.9998 / extent;
    out.scale.setScalar(s);
    out.position.set(-center.x * s, -center.y * s, -center.z * s);
  }
  __AGAIN__
  return out;
}
