// Height map -> building blocks, the browser version of src/sat2city/geo/lod1.py.

const EARTH_R = 6378137;

// Bilinear resize of interleaved pixels. When shrinking, the filter widens so detail is averaged
// instead of skipped (same as antialias=True in PyTorch).
export function resize(src, w, h, channels, newW, newH) {
  const filter = (from, to) => {
    const scale = from / to, radius = Math.max(scale, 1);
    return Array.from({ length: to }, (_, i) => {
      const centre = (i + 0.5) * scale;
      const first = Math.max(Math.round(centre - radius), 0), last = Math.min(Math.round(centre + radius), from);
      const weights = [];
      for (let j = first; j < last; j++) weights.push(Math.max(0, 1 - Math.abs(j + 0.5 - centre) / radius));
      const total = weights.reduce((a, b) => a + b, 0);
      return { first, weights: weights.map(v => v / total) };
    });
  };
  const rows = new Float32Array(newW * h * channels);
  filter(w, newW).forEach(({ first, weights }, x) => {
    for (let y = 0; y < h; y++) for (let c = 0; c < channels; c++) {
      let sum = 0;
      for (let k = 0; k < weights.length; k++) sum += weights[k] * src[(y * w + first + k) * channels + c];
      rows[(y * newW + x) * channels + c] = sum;
    }
  });
  const out = new Float32Array(newW * newH * channels), stride = newW * channels;
  filter(h, newH).forEach(({ first, weights }, y) => {
    for (let i = 0; i < stride; i++) {
      let sum = 0;
      for (let k = 0; k < weights.length; k++) sum += weights[k] * rows[(first + k) * stride + i];
      out[y * stride + i] = sum;
    }
  });
  return out;
}

// Connected blobs (diagonals count) of pixels at or above minHeight. Blobs under minPixels are dropped.
export function labelBlobs(height, w, h, minHeight, minPixels) {
  const labels = new Int32Array(w * h), seen = new Uint8Array(w * h), blobs = [];
  for (let start = 0; start < labels.length; start++) {
    if (seen[start] || !(height[start] >= minHeight)) continue;
    const pixels = [start];
    seen[start] = 1;
    for (let i = 0; i < pixels.length; i++) {
      const x = pixels[i] % w, y = (pixels[i] - x) / w;
      for (let ny = Math.max(y - 1, 0); ny <= Math.min(y + 1, h - 1); ny++)
        for (let nx = Math.max(x - 1, 0); nx <= Math.min(x + 1, w - 1); nx++) {
          const n = ny * w + nx;
          if (!seen[n] && height[n] >= minHeight) { seen[n] = 1; pixels.push(n); }
        }
    }
    if (pixels.length < minPixels) continue;
    blobs.push(pixels);
    for (const p of pixels) labels[p] = blobs.length;
  }
  return { labels, blobs };
}

const area = ring => ring.reduce((sum, [x, y], i) => {
  const [nx, ny] = ring[(i + 1) % ring.length];
  return sum + (x * ny - nx * y) / 2;
}, 0);

function contains(ring, x, y) {
  let inside = false;
  ring.forEach(([ax, ay], i) => {
    const [bx, by] = ring[(i + 1) % ring.length];
    if ((ay > y) !== (by > y) && x < ax + (y - ay) * (bx - ax) / (by - ay)) inside = !inside;
  });
  return inside;
}

// Douglas-Peucker on a closed ring, split at its first point and the point farthest from it.
function simplify(ring, tolerance) {
  const cut = pts => {
    const [ax, ay] = pts[0], [bx, by] = pts[pts.length - 1], len = Math.hypot(bx - ax, by - ay);
    let worst = 0, at = 0;
    for (let i = 1; i < pts.length - 1; i++) {
      const d = Math.abs((bx - ax) * (pts[i][1] - ay) - (by - ay) * (pts[i][0] - ax)) / len;
      if (d > worst) { worst = d; at = i; }
    }
    return worst <= tolerance ? [pts[0]] : [...cut(pts.slice(0, at + 1)), ...cut(pts.slice(at))];
  };
  const dist = ring.map(([x, y]) => Math.hypot(x - ring[0][0], y - ring[0][1]));
  const far = dist.indexOf(Math.max(...dist));
  return [...cut(ring.slice(0, far + 1)), ...cut([...ring.slice(far), ring[0]])];
}

// Outlines per label, as [{ outer, holes }]. Walks along pixel edges with the blob on the right.
export function outlines(labels, w, h) {
  const STEP = [[1, 0], [0, 1], [-1, 0], [0, -1]];       // right, down, left, up
  const INSIDE = [[0, 0], [-1, 0], [-1, -1], [0, -1]];   // blob pixel next to an edge, relative to its start
  const at = (x, y) => (x < 0 || y < 0 || x >= w || y >= h ? 0 : labels[y * w + x]);
  const W = w + 1, edges = new Uint8Array(W * (h + 1));   // bit d set: an edge leaves this corner in direction d
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    if (!at(x, y)) continue;
    if (!at(x, y - 1)) edges[y * W + x] |= 1;
    if (!at(x + 1, y)) edges[y * W + x + 1] |= 2;
    if (!at(x, y + 1)) edges[(y + 1) * W + x + 1] |= 4;
    if (!at(x - 1, y)) edges[(y + 1) * W + x] |= 8;
  }
  const byLabel = new Map(), holes = [];
  for (let start = 0; start < edges.length; start++) for (let d0 = 0; d0 < 4; d0++) {
    if (!(edges[start] & (1 << d0))) continue;
    const x0 = start % W, y0 = (start - x0) / W, ring = [], used = [];
    let x = x0, y = y0, d = d0, last = -1;
    do {
      if (d !== last) ring.push([x, y]);
      used.push([y * W + x, d]);
      last = d;
      x += STEP[d][0]; y += STEP[d][1];
      d = [(d + 1) % 4, d, (d + 3) % 4].find(n => edges[y * W + x] & (1 << n));
    } while (x !== x0 || y !== y0 || d !== d0);
    for (const [v, dir] of used) edges[v] &= ~(1 << dir);

    const px = x0 + INSIDE[d0][0], py = y0 + INSIDE[d0][1], label = at(px, py);
    if (area(ring) > 0) {
      if (!byLabel.has(label)) byLabel.set(label, []);
      byLabel.get(label).push({ outer: ring, holes: [] });
    } else holes.push({ label, ring, px, py });
  }
  for (const { label, ring, px, py } of holes)
    byLabel.get(label).find(p => contains(p.outer, px + 0.5, py + 0.5)).holes.push(ring);
  return byLabel;
}

export function pixelToLonLat(x, y, [lon, lat], gsd) {
  const deg = 180 / Math.PI;
  return [lon + deg * x * gsd / (EARTH_R * Math.cos(lat / deg)), lat - deg * y * gsd / EARTH_R];
}

// One GeoJSON feature per blob, with its median height.
export function toFeatures(height, w, h, { gsd, origin, minHeight, minArea }) {
  const { labels, blobs } = labelBlobs(height, w, h, minHeight, Math.ceil(minArea / gsd ** 2));
  const features = [];
  for (const [label, parts] of outlines(labels, w, h)) {
    const close = ring => [...ring, ring[0]].map(([x, y]) => pixelToLonLat(x, y, origin, gsd));
    const polygons = parts.map(({ outer, holes }) => [outer, ...holes].map(r => simplify(r, 1)))
      .filter(([outer]) => outer.length > 2)
      .map(rings => rings.filter(r => r.length > 2).map(close));
    if (!polygons.length) continue;
    const pixels = blobs[label - 1], values = Float32Array.from(pixels, p => height[p]).sort();
    const mid = values.length >> 1, median = values.length % 2 ? values[mid] : (values[mid - 1] + values[mid]) / 2;
    features.push({
      type: "Feature",
      geometry: { type: "MultiPolygon", coordinates: polygons },
      properties: { id: label, height_m: +median.toFixed(2), floors: Math.max(1, Math.round(median / 3)),
                    area_m2: +(pixels.length * gsd ** 2).toFixed(1) },
    });
  }
  return features;
}
