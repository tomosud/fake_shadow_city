// 街データの読み込みと、「どのマスがどの 2 灯を持つか」「どのライトがどの遮蔽物を見るか」の割り当て
import { packColor, packHalf2, packOct } from './math.js';

export const SLOTS = 16, LIST = 64, NONE = 0xffffffff, SAMPLES = 8;
const BULB_KINDS = new Set(['street', 'wall', 'balcony', 'foot', 'canopy', 'interior', 'uplight', 'mid', 'signal']);
const GRID = 8;
const key = (x, z) => (x + 4096) * 8192 + (z + 4096);

export async function loadCity(progress) {
  const [meta, bin] = await Promise.all([
    fetch('assets/city.json').then(r => r.json()),
    fetch('assets/city.bin.gz').then(r => new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()),
  ]);
  progress('街データを展開');
  return new City(meta, bin);
}

// 点に最も近い三角形上の点 (重心座標)。Ericson, Real-Time Collision Detection 5.1.5
function closest(p, a, b, c) {
  const S = (u, v) => [u[0] - v[0], u[1] - v[1], u[2] - v[2]], D = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  const ab = S(b, a), ac = S(c, a), ap = S(p, a), d1 = D(ab, ap), d2 = D(ac, ap); if (d1 <= 0 && d2 <= 0) return [1, 0, 0];
  const bp = S(p, b), d3 = D(ab, bp), d4 = D(ac, bp); if (d3 >= 0 && d4 <= d3) return [0, 1, 0];
  const vc = d1 * d4 - d3 * d2; if (vc <= 0 && d1 >= 0 && d3 <= 0) { const v = d1 / (d1 - d3 || 1); return [1 - v, v, 0]; }
  const cp = S(p, c), d5 = D(ab, cp), d6 = D(ac, cp); if (d6 >= 0 && d5 <= d6) return [0, 0, 1];
  const vb = d5 * d2 - d1 * d6; if (vb <= 0 && d2 >= 0 && d6 <= 0) { const w = d2 / (d2 - d6 || 1); return [1 - w, 0, w]; }
  const va = d3 * d6 - d5 * d4; if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { const w = (d4 - d3) / (d4 - d3 + d5 - d6 || 1); return [0, 1 - w, w]; }
  const k = 1 / (va + vb + vc || 1); return [1 - (vb + vc) * k, vb * k, vc * k];
}

class City {
  constructor(meta, bin) {
    Object.assign(this, meta);
    const vb = meta.vertexCount * 24;
    this.vertexData = new Uint8Array(bin, 0, vb);
    this.indexData = new Uint32Array(bin.slice(vb));
    this.vf = new Float32Array(bin, 0, vb / 4);
    this.vu = new Uint32Array(bin, 0, vb / 4);
    this.vi8 = new Int8Array(bin, 0, vb);
    let r = 0;
    this.instances.forEach((o, i) => { o.i = i; o.rb = r; r += this.meshes[o.m].cells; o.scale = Math.hypot(o.x[0], o.x[4], o.x[8]); });
    this.receiverCount = r;
    this.lights.forEach(l => { l.cd = l.c.map(v => v * l.lm); });
    this.handLight = this.lights.length;      // 手持ちのライトは最後の番号
    this.lights.push({ o: -1, p: [0, -999, 0], d: [0, 0, 0], w: 4 * Math.PI, c: [1, 0.8, 0.55], cd: [1500, 1200, 825], r: 0, s: 0.08, k: 'hand' });
    this.slotBuf = new ArrayBuffer(r * SLOTS * 32);
    this.slotF = new Float32Array(this.slotBuf); this.slotU = new Uint32Array(this.slotBuf);
    this.lightBuf = new ArrayBuffer(this.lights.length * 32);
    this.lightF = new Float32Array(this.lightBuf); this.lightU = new Uint32Array(this.lightBuf);
    this.lists = new Uint32Array(this.lights.length * LIST);
    this.staticLists = this.lights.map(() => []);
    this.best = new Map();                                             // (マス, 灯) -> その灯がいちばん強く当たる点
    this.ratio = new Map(); this.see = new Map();                      // 先に調べた見え具合 (マス, 灯) -> 得点
    this.buildCells();
    this.buildReceivers();
    this.buildHeight();
    this.lights.forEach((l, i) => this.writeLight(i));
  }

  // マスごとの箱と、面積に比例した 8 個の標本点 (局所座標)
  buildCells() {
    const { vf, vu, vi8, indexData: ix } = this;
    for (const m of this.meshes) {
      const n = m.cells, box = new Float32Array(n * 6), area = new Float64Array(n);
      for (let i = 0; i < n; i++) box.set([1e9, 1e9, 1e9, -1e9, -1e9, -1e9], i * 6);
      const A = new Float64Array(m.count / 3), cell = new Uint32Array(m.count / 3);
      for (let t = 0; t < A.length; t++) {
        const a = ix[m.first + t * 3] * 6, b = ix[m.first + t * 3 + 1] * 6, c = ix[m.first + t * 3 + 2] * 6;
        const k = cell[t] = vu[a + 5];
        for (const v of [a, b, c]) for (let j = 0; j < 3; j++) {
          box[k * 6 + j] = Math.min(box[k * 6 + j], vf[v + j]); box[k * 6 + 3 + j] = Math.max(box[k * 6 + 3 + j], vf[v + j]);
        }
        const x1 = vf[b] - vf[a], y1 = vf[b + 1] - vf[a + 1], z1 = vf[b + 2] - vf[a + 2], x2 = vf[c] - vf[a], y2 = vf[c + 1] - vf[a + 1], z2 = vf[c + 2] - vf[a + 2];
        A[t] = Math.hypot(y1 * z2 - z1 * y2, z1 * x2 - x1 * z2, x1 * y2 - y1 * x2) / 2 + 1e-9;
        area[k] += A[t];
      }
      const pts = new Float32Array(n * SAMPLES * 6), acc = new Float64Array(n), done = new Uint8Array(n);
      for (let t = 0; t < A.length; t++) {
        const k = cell[t]; acc[k] += A[t];
        while (done[k] < SAMPLES && acc[k] >= (done[k] + 0.5) / SAMPLES * area[k] - 1e-9) {
          const j = done[k]++, u = (j * 0.7549 + 0.31) % 1, v = (j * 0.5698 + 0.17) % 1, s = Math.sqrt(u), w = [1 - s, s * (1 - v), s * v];
          for (let c = 0; c < 3; c++) {
            const q = ix[m.first + t * 3 + c];
            for (let d = 0; d < 3; d++) { pts[(k * SAMPLES + j) * 6 + d] += vf[q * 6 + d] * w[c]; pts[(k * SAMPLES + j) * 6 + 3 + d] += vi8[q * 24 + 12 + d] / 127 * w[c]; }
          }
        }
      }
      m.box = box; m.pts = pts;
      // マスごとの三角形 (多いマスは面積の大きい順に 160 枚まで)
      m.tris = Array.from({ length: n }, () => []);
      for (let t = 0; t < A.length; t++) m.tris[cell[t]].push(t);
      m.tris = m.tris.map(a => a.length > 160 ? a.sort((p, q) => A[q] - A[p]).slice(0, 160) : a);
    }
  }

  // 受け手のワールドの標本点と箱
  buildReceivers() {
    this.samples = new Float32Array(this.receiverCount * SAMPLES * 8);
    this.rbox = new Float32Array(this.receiverCount * 6);
    this.rinst = new Uint32Array(this.receiverCount);
    for (const o of this.instances) this.updateReceivers(o);
  }
  updateReceivers(o) {
    const m = this.meshes[o.m], x = o.x, S = this.samples, B = this.rbox, leaf = m.role === 'tree' || m.role === 'plant' ? 1 : 0;
    for (let c = 0; c < m.cells; c++) {
      const r = o.rb + c; this.rinst[r] = o.i;
      for (let j = 0; j < SAMPLES; j++) {
        const a = (c * SAMPLES + j) * 6, b = (r * SAMPLES + j) * 8, P = m.pts;
        for (let d = 0; d < 3; d++) {
          S[b + d] = x[d * 4] * P[a] + x[d * 4 + 1] * P[a + 1] + x[d * 4 + 2] * P[a + 2] + x[d * 4 + 3];
          S[b + 4 + d] = (x[d * 4] * P[a + 3] + x[d * 4 + 1] * P[a + 4] + x[d * 4 + 2] * P[a + 5]) / o.scale;
        }
        S[(r * SAMPLES + j) * 8 + 7] = leaf;
      }
      for (let d = 0; d < 3; d++) {
        let lo = x[d * 4 + 3], hi = lo;
        for (let e = 0; e < 3; e++) { const p = x[d * 4 + e] * m.box[c * 6 + e], q = x[d * 4 + e] * m.box[c * 6 + 3 + e]; lo += Math.min(p, q); hi += Math.max(p, q); }
        B[r * 6 + d] = lo; B[r * 6 + 3 + d] = hi;
      }
    }
  }

  buildHeight() {
    // 地面の高さマップ (映り込みの帯と、歩く人の足元)
    let x0 = 1e9, z0 = 1e9, x1 = -1e9, z1 = -1e9;
    for (const l of this.lights) if (l.r) { x0 = Math.min(x0, l.p[0]); x1 = Math.max(x1, l.p[0]); z0 = Math.min(z0, l.p[2]); z1 = Math.max(z1, l.p[2]); }
    x0 -= 30; z0 -= 30; x1 += 30; z1 += 30;
    const n = 1024, H = new Float32Array(n * n).fill(-1e3), sx = n / (x1 - x0), sz = n / (z1 - z0);
    for (const o of this.instances) {
      const m = this.meshes[o.m]; if (!m.ground && m.role !== 'floor') continue;
      for (let t = 0; t < m.count; t += 3) {
        const P = [0, 1, 2].map(k => {
          const v = this.indexData[m.first + t + k] * 6, f = this.vf, x = o.x;
          const p = [0, 1, 2].map(d => x[d * 4] * f[v] + x[d * 4 + 1] * f[v + 1] + x[d * 4 + 2] * f[v + 2] + x[d * 4 + 3]);
          return [(p[0] - x0) * sx - 0.5, (p[2] - z0) * sz - 0.5, p[1]];
        });
        const [a, b, c] = P, den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
        if (Math.abs(den) < 1e-6) continue;
        const u0 = Math.max(0, Math.ceil(Math.min(a[0], b[0], c[0]))), u1 = Math.min(n - 1, Math.floor(Math.max(a[0], b[0], c[0])));
        const v0 = Math.max(0, Math.ceil(Math.min(a[1], b[1], c[1]))), v1 = Math.min(n - 1, Math.floor(Math.max(a[1], b[1], c[1])));
        for (let v = v0; v <= v1; v++) for (let u = u0; u <= u1; u++) {
          const w0 = ((b[1] - c[1]) * (u - c[0]) + (c[0] - b[0]) * (v - c[1])) / den, w1 = ((c[1] - a[1]) * (u - c[0]) + (a[0] - c[0]) * (v - c[1])) / den, w2 = 1 - w0 - w1;
          if (w0 < -1e-3 || w1 < -1e-3 || w2 < -1e-3) continue;
          H[v * n + u] = Math.max(H[v * n + u], w0 * a[2] + w1 * b[2] + w2 * c[2]);
        }
      }
    }
    for (let pass = 0; pass < 24; pass++) {   // 建物の下などの穴を周りの値で埋める
      let left = 0; const G = H.slice();
      for (let v = 0; v < n; v++) for (let u = 0; u < n; u++) if (H[v * n + u] < -900) {
        let s = 0, k = 0;
        for (const [a, b] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { const p = u + a, q = v + b; if (p >= 0 && q >= 0 && p < n && q < n && H[q * n + p] > -900) { s += H[q * n + p]; k++; } }
        if (k) G[v * n + u] = s / k; else left++;
      }
      H.set(G); if (!left) break;
    }
    for (let i = 0; i < H.length; i++) if (H[i] < -900) H[i] = 0;
    this.height = { n, x0, z0, w: x1 - x0, d: z1 - z0, data: H };
  }
  heightAt(x, z) {
    const h = this.height, u = Math.floor((x - h.x0) / h.w * h.n), v = Math.floor((z - h.z0) / h.d * h.n);
    return u < 0 || v < 0 || u >= h.n || v >= h.n ? 0 : h.data[v * h.n + u];
  }

  packLight(l, F, U, at, id) {
    F[at] = l.p[0]; F[at + 1] = l.p[1]; F[at + 2] = l.p[2]; F[at + 3] = l.r;
    U[at + 4] = packColor(l.cd); U[at + 5] = packOct(l.d); U[at + 6] = packHalf2(l.w, l.s); U[at + 7] = id;
  }
  writeLight(i) {
    const l = this.lights[i];
    this.packLight(l, this.lightF, this.lightU, i * 8, (i | (BULB_KINDS.has(l.k) || l.k === 'hand' ? 0x80000000 : 0)) >>> 0);
  }

  // 影を落とす部品の表。起動時に全ライト、動く物は毎フレーム足す
  isMover(o) { return (this.meshes[o.m].f & 8) !== 0; }
  buildLists() {
    const cells = new Map();
    this.obox = new Map();
    for (const o of this.instances) {
      const m = this.meshes[o.m]; if (!m.sdf || this.isMover(o)) continue;
      const b = this.instBox(o); this.obox.set(o.i, b);
      for (let x = Math.floor(b[0] / GRID); x <= Math.floor(b[3] / GRID); x++) for (let z = Math.floor(b[2] / GRID); z <= Math.floor(b[5] / GRID); z++) {
        const k = key(x, z); let a = cells.get(k); if (!a) cells.set(k, a = []); a.push(o.i);
      }
    }
    this.occGrid = cells;
    this.lights.forEach((l, i) => { this.staticLists[i] = this.gather(l); this.writeList(i, []); });
  }
  instBox(o) {
    const m = this.meshes[o.m], x = o.x, b = new Float32Array(6);
    for (let d = 0; d < 3; d++) {
      let lo = x[d * 4 + 3], hi = lo;
      for (let e = 0; e < 3; e++) { const p = x[d * 4 + e] * m.lo[e], q = x[d * 4 + e] * m.hi[e]; lo += Math.min(p, q); hi += Math.max(p, q); }
      b[d] = lo; b[3 + d] = hi;
    }
    return b;
  }
  touches(l, o) {
    // ライトの球 (スポットは円錐も) と部品の向きつき箱
    const m = this.meshes[o.m], x = o.x, s2 = o.scale * o.scale;
    const q = [0, 1, 2].map(d => l.p[d] - x[d * 4 + 3]);
    let d2 = 0;
    for (let e = 0; e < 3; e++) {
      const v = (q[0] * x[e] + q[1] * x[4 + e] + q[2] * x[8 + e]) / s2, k = Math.max(m.lo[e] - v, v - m.hi[e], 0);
      d2 += k * k;
    }
    if (d2 * s2 > l.r * l.r) return false;
    if (l.w < 12) {
      const c = [0, 1, 2].map(d => { let v = x[d * 4 + 3]; for (let e = 0; e < 3; e++) v += x[d * 4 + e] * (m.lo[e] + m.hi[e]) / 2; return v - l.p[d]; });
      const R = Math.hypot(m.hi[0] - m.lo[0], m.hi[1] - m.lo[1], m.hi[2] - m.lo[2]) / 2 * o.scale, D = Math.hypot(...c);
      if (D > R) {
        const ang = Math.acos(Math.max(-1, Math.min(1, (c[0] * l.d[0] + c[1] * l.d[1] + c[2] * l.d[2]) / D)));
        if (ang - Math.asin(R / D) > Math.acos(Math.max(-1, 1 - l.w / (2 * Math.PI)))) return false;
      }
    }
    return true;
  }
  // 粗い距離場の部品に灯がめり込むほど近いと、灯のすぐ横で嘘の影が出る。その部品は、この灯の影には使わない
  tooCoarse(l, o) {
    const m = this.meshes[o.m], vox = (m.brick ? m.brick.voxel : 0) * o.scale; if (vox < 0.3) return false;
    const x = o.x, s2 = o.scale * o.scale, w = [0, 1, 2].map(d => l.p[d] - x[d * 4 + 3]), L = [0, 1, 2].map(e => (w[0] * x[e] + w[1] * x[4 + e] + w[2] * x[8 + e]) / s2);
    const lim = vox * 0.6 / o.scale, { vf, indexData: ix } = this;
    for (let e = 0; e < 3; e++) if (L[e] < m.lo[e] - lim || L[e] > m.hi[e] + lim) return false;
    for (let t = m.first; t < m.first + m.count; t += 3) {
      const a = ix[t] * 6, b = ix[t + 1] * 6, c = ix[t + 2] * 6; let out = false;
      for (let e = 0; e < 3 && !out; e++) out = Math.min(vf[a + e], vf[b + e], vf[c + e]) > L[e] + lim || Math.max(vf[a + e], vf[b + e], vf[c + e]) < L[e] - lim;
      if (out) continue;
      const v = [a, b, c].map(q => [vf[q], vf[q + 1], vf[q + 2]]), k = closest(L, v[0], v[1], v[2]);
      if (Math.hypot(...[0, 1, 2].map(e => v[0][e] * k[0] + v[1][e] * k[1] + v[2][e] * k[2] - L[e])) < lim) return true;
    }
    return false;
  }
  gather(l) {
    if (!l.r) return [];
    const seen = new Set(), out = [];
    for (let x = Math.floor((l.p[0] - l.r) / GRID); x <= Math.floor((l.p[0] + l.r) / GRID); x++) for (let z = Math.floor((l.p[2] - l.r) / GRID); z <= Math.floor((l.p[2] + l.r) / GRID); z++) {
      for (const i of this.occGrid.get(key(x, z)) || []) {
        if (seen.has(i) || i === l.o) continue; seen.add(i);
        const o = this.instances[i];
        if (this.touches(l, o) && !this.tooCoarse(l, o)) out.push(i);
      }
    }
    // 見かけの大きい物から (早く塞がるほど歩数が減る)
    const w = i => { const b = this.obox.get(i), d = Math.hypot(...[0, 1, 2].map(k => Math.max(b[k] - l.p[k], l.p[k] - b[k + 3], 0))); return (b[3] - b[0] + b[5] - b[2]) * (b[4] - b[1]) / (d * d + 0.3); };
    return out.map(i => [w(i), i]).sort((a, b) => b[0] - a[0]).slice(0, LIST - 5).map(a => a[1]);
  }
  writeList(i, extra) {
    const s = this.staticLists[i], a = i * LIST, n = Math.min(s.length + extra.length, LIST - 1);
    this.lists[a] = n;
    for (let k = 0; k < n; k++) this.lists[a + 1 + k] = k < extra.length ? extra[k] : s[k - extra.length];
  }

  // ---- 灯の割り当て
  buildLightGrid() {
    this.lightGrid = new Map();
    this.lights.forEach((l, i) => { if (l.r) this.gridLight(i, true); });
  }
  gridLight(i, put) {
    const l = this.lights[i];
    for (let x = Math.floor((l.p[0] - l.r) / GRID); x <= Math.floor((l.p[0] + l.r) / GRID); x++) for (let z = Math.floor((l.p[2] - l.r) / GRID); z <= Math.floor((l.p[2] + l.r) / GRID); z++) {
      const k = key(x, z); let a = this.lightGrid.get(k);
      if (put) { if (!a) this.lightGrid.set(k, a = []); a.push(i); } else if (a) this.lightGrid.set(k, a.filter(j => j !== i));
    }
  }
  // マスの中で、その灯がいちばん強く当たる点。標本点 8 個だけだと、端にだけ届く灯を取りこぼして境目で光が切れる
  bestPoint(l, r) {
    const o = this.instances[this.rinst[r]], m = this.meshes[o.m], x = o.x, { vf, vi8, indexData: ix } = this, s2 = o.scale * o.scale;
    const w = [0, 1, 2].map(d => l.p[d] - x[d * 4 + 3]), L = [0, 1, 2].map(e => (w[0] * x[e] + w[1] * x[4 + e] + w[2] * x[8 + e]) / s2);
    const leaf = this.samples[r * SAMPLES * 8 + 7]; let top = 0, P = null, N = null;
    // スポットは最寄りの点が円錐の外に出ることがあるので、軸に沿った点からの最寄りも調べる
    const cone = l.w < 12, ax = cone ? [0, 1, 2].map(e => (l.d[0] * x[e] + l.d[1] * x[4 + e] + l.d[2] * x[8 + e]) / s2) : null, edge = 1 - l.w / (2 * Math.PI);
    const from = cone ? [0, 0.12, 0.25, 0.45, 0.7, 1].map(k => L.map((v, e) => v + ax[e] * l.r * k)) : [L];
    for (const t of m.tris[r - o.rb]) {
      const i = [0, 1, 2].map(k => ix[m.first + t * 3 + k]), v = i.map(q => [vf[q * 6], vf[q * 6 + 1], vf[q * 6 + 2]]);
      for (const f of from) {
        const b = closest(f, v[0], v[1], v[2]), p = [0, 1, 2].map(d => v[0][d] * b[0] + v[1][d] * b[1] + v[2][d] * b[2]);
        const n = [0, 1, 2].map(d => (vi8[i[0] * 24 + 12 + d] * b[0] + vi8[i[1] * 24 + 12 + d] * b[1] + vi8[i[2] * 24 + 12 + d] * b[2]) / 127);
        const u = [L[0] - p[0], L[1] - p[1], L[2] - p[2]], d2 = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) * s2; if (d2 > l.r * l.r) continue;
        const D = Math.sqrt(d2) + 1e-4, c = (u[0] * n[0] + u[1] * n[1] + u[2] * n[2]) * o.scale / D;
        let e = (leaf ? Math.max(0, c * 0.6 + 0.4) : c) / Math.max(d2, 0.04);
        if (cone) { const k = Math.max(0, Math.min(1, (-(u[0] * ax[0] + u[1] * ax[1] + u[2] * ax[2]) * s2 / D - edge) / ((1 - edge) * 0.45))); e *= k * k * (3 - 2 * k); }
        if (e > top) { top = e; P = p; N = n; }
      }
    }
    if (!P) return null;
    return [...[0, 1, 2].map(d => x[d * 4] * P[0] + x[d * 4 + 1] * P[1] + x[d * 4 + 2] * P[2] + x[d * 4 + 3]), leaf, ...[0, 1, 2].map(d => (x[d * 4] * N[0] + x[d * 4 + 1] * N[1] + x[d * 4 + 2] * N[2]) / o.scale), 1];
  }
  bestOf(i, r) {
    if (this.isMover(this.instances[this.rinst[r]])) return null;
    if (i === this.handLight) return this.bestPoint(this.lights[i], r);
    const k = r * 8192 + i; let b = this.best.get(k);
    if (b === undefined) this.best.set(k, b = this.bestPoint(this.lights[i], r));
    return b;
  }
  score(l, r, best) {
    // 標本点 8 個と、いちばん強く当たる点での照度。平均と最大を混ぜる
    const lum = (l.cd[0] * 0.3 + l.cd[1] * 0.5 + l.cd[2] * 0.2) / l.w, r2 = l.r * l.r, edge = 1 - l.w / (2 * Math.PI);
    let sum = 0, mx = 0;
    for (let j = 0; j <= SAMPLES; j++) {
      if (j === SAMPLES && !best) break;
      const S = j === SAMPLES ? best : this.samples, b = j === SAMPLES ? 0 : (r * SAMPLES + j) * 8, x = l.p[0] - S[b], y = l.p[1] - S[b + 1], z = l.p[2] - S[b + 2], d2 = x * x + y * y + z * z;
      if (d2 > r2) continue;
      const d = Math.sqrt(d2) + 1e-4, c = (x * S[b + 4] + y * S[b + 5] + z * S[b + 6]) / d, nl = (j === SAMPLES ? S[3] : S[b + 7]) ? Math.max(0, c * 0.6 + 0.4) * 0.7 : c; if (nl <= 0) continue;
      let e = nl / Math.max(d2, 0.04); const q = d2 / r2; e *= (1 - q * q) ** 2;
      if (l.w < 12) { const k = Math.max(0, Math.min(1, (-(x * l.d[0] + y * l.d[1] + z * l.d[2]) / d - edge) / ((1 - edge) * 0.45))); e *= k * k * (3 - 2 * k) * 1.35; }
      if (j < SAMPLES) sum += e; if (e > mx) mx = e;
    }
    return (sum / SAMPLES * 0.7 + mx * 0.3) * lum;
  }
  assign(r) {
    const B = this.rbox, a = r * 6, c = [], seen = new Set();
    for (let x = Math.floor(B[a] / GRID); x <= Math.floor(B[a + 3] / GRID); x++) for (let z = Math.floor(B[a + 2] / GRID); z <= Math.floor(B[a + 5] / GRID); z++) {
      const g = this.lightGrid.get(key(x, z)); if (!g) continue;
      for (const i of g) {
        if (seen.has(i)) continue; seen.add(i);
        const l = this.lights[i]; let d2 = 0;
        for (let k = 0; k < 3; k++) { const e = Math.max(B[a + k] - l.p[k], l.p[k] - B[a + 3 + k], 0); d2 += e * e; }
        if (d2 >= l.r * l.r) continue;
        const known = this.see.get(r * 8192 + i);
        const s = known !== undefined ? known : this.score(l, r, this.bestOf(i, r)) + 1e-4 / (1 + d2);
        if (s > 2e-3) c.push([s, i]);
      }
    }
    c.sort((p, q) => q[0] - p[0]);
    const mover = this.isMover(this.instances[this.rinst[r]]);
    // 最後の枠は灯ではなく、5 灯目から先をまとめた「マスの平均の光」1 色
    const rest = [0, 0, 0];
    for (let k = 4; k < c.length; k++) {
      const [s, i] = c[k], q = this.lights[i].cd, lum = q[0] * 0.3 + q[1] * 0.5 + q[2] * 0.2;
      for (let d = 0; d < 3; d++) rest[d] += s * 0.85 * q[d] / lum;
    }
    this.slotU[(r * SLOTS + SLOTS - 1) * 8 + 4] = packColor(rest); this.slotU[(r * SLOTS + SLOTS - 1) * 8 + 7] = NONE;
    for (let k = 0; k < SLOTS - 1; k++) {
      const at = (r * SLOTS + k) * 8;
      if (k < c.length) this.packLight(this.lights[c[k][1]], this.slotF, this.slotU, at, (c[k][1] | ((this.ratio.get(r * 8192 + c[k][1]) ?? (mover ? 160 : 255)) << 16)) >>> 0); else this.slotU[at + 7] = NONE;
    }
    return c;
  }
  assignAll() {
    const st = { lit: 0, over: 0, kept: 0, total: 0, hist: new Array(6).fill(0) };
    for (let r = 0; r < this.receiverCount; r++) {
      const c = this.assign(r); if (!c.length) continue;
      st.lit++; const sum = c.reduce((s, v) => s + v[0], 0), top = c[0][0] + (c[1] ? c[1][0] : 0), n = c.filter(v => v[0] > sum * 0.03).length;
      st.total += sum; st.kept += top; st.hist[Math.min(n, 5)]++; if (n > 2) st.over++;
    }
    this.stats = st;
  }
  // GPU で調べた「見え具合つきの得点」を入れて順位を付け直す
  applySeen(score) {
    for (let r = 0; r < this.receiverCount; r++) for (let k = 0; k < SLOTS - 1; k++) {
      const raw = this.slotU[(r * SLOTS + k) * 8 + 7], id = raw & 0xffff; if (raw === NONE || this.isMover(this.instances[this.rinst[r]])) break;
      const v = score[r * SLOTS + k];
      this.see.set(r * 8192 + id, v);
      this.ratio.set(r * 8192 + id, Math.round(255 * Math.min(1, v / Math.max(this.score(this.lights[id], r, this.bestOf(id, r)), 1e-6))));
    }
    this.assignAll();
  }
  receiversNear(p, r) {
    const out = [], B = this.rbox;
    for (let i = 0; i < this.receiverCount; i++) {
      const a = i * 6; let d2 = 0;
      for (let k = 0; k < 3; k++) { const e = Math.max(B[a + k] - p[k], p[k] - B[a + 3 + k], 0); d2 += e * e; }
      if (d2 < r * r) out.push(i);
    }
    return out;
  }
}
