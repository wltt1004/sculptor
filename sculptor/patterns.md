## Handy patterns

Write small helpers of your own at the top of `generate` and use them throughout, for example:
```js
const mesh = (parent, geo, mat, pos = [0, 0, 0], rot = [0, 0, 0]) => { const m = new THREE.Mesh(geo, mat); m.position.set(...pos); m.rotation.set(...rot); parent.add(m); return m; };
// paint(u, v, x, y) returns [r, g, b] in 0..255; u runs to the right and v up on planes, u around and v up on turned shapes
const texture = (w, h, paint) => {
  const data = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const c = paint(x / w, y / h, x, y), i = (y * w + x) * 4; data[i] = c[0]; data[i + 1] = c[1]; data[i + 2] = c[2]; data[i + 3] = 255; }
  const t = new THREE.DataTexture(data, w, h);
  t.colorSpace = THREE.SRGBColorSpace; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; t.anisotropy = 8; t.needsUpdate = true;
  return t;
};
const random = (seed) => () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };   // the same numbers on every run
```
- Colour textures use SRGBColorSpace, bump maps none. A geometry with a map needs UVs; ExtrudeGeometry and ShapeGeometry have UVs in the shape's own units.
- Good forms: LatheGeometry for everything turned (go up the outside, over the rim and down the inside for a vessel), ExtrudeGeometry of a
  Shape with holes and a small bevel for plates, frames and letters, TubeGeometry along a CatmullRomCurve3 for wires, ropes, stems and
  straps, and BufferGeometry over a (u, v) grid with computeVertexNormals for every surface that is none of these: bodies, cloth, shells,
  horns, petals, hulls. Vertex colours shade such surfaces cheaply (`vertexColors: true` with a white material).
- Boxes with sharp edges look artificial: extrude a rounded rectangle, or bevel.
- Repeat small parts with InstancedMesh and setMatrixAt, with setColorAt for slightly different tones.
