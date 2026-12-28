export const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const add = (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const norm = a => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

// 逆 Z・無限遠 (近い = 1, 遠い = 0)
export function viewProj(eye, yaw, pitch, fovY, aspect, near) {
  const f = [Math.cos(pitch) * Math.sin(yaw), Math.sin(pitch), -Math.cos(pitch) * Math.cos(yaw)];
  const r = norm(cross(f, [0, 1, 0])), u = cross(r, f), s = 1 / Math.tan(fovY / 2);
  const V = [r[0], u[0], -f[0], 0, r[1], u[1], -f[1], 0, r[2], u[2], -f[2], 0, -dot(r, eye), -dot(u, eye), dot(f, eye), 1];
  const P = [s / aspect, 0, 0, 0, 0, s, 0, 0, 0, 0, 0, -1, 0, 0, near, 0];
  return { m: mul(P, V), f, r, u };
}
export function mul(a, b) {
  const o = new Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
  }
  return o;
}
export function invert(m) {
  const a = Array.from({ length: 4 }, (_, r) => [m[r], m[4 + r], m[8 + r], m[12 + r], +(r === 0), +(r === 1), +(r === 2), +(r === 3)]);
  for (let c = 0; c < 4; c++) {
    let p = c;
    for (let r = c + 1; r < 4; r++) if (Math.abs(a[r][c]) > Math.abs(a[p][c])) p = r;
    [a[c], a[p]] = [a[p], a[c]];
    const d = a[c][c];
    for (let k = 0; k < 8; k++) a[c][k] /= d;
    for (let r = 0; r < 4; r++) if (r !== c) { const f = a[r][c]; if (f) for (let k = 0; k < 8; k++) a[r][k] -= f * a[c][k]; }
  }
  const o = new Array(16);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) o[c * 4 + r] = a[r][4 + c];
  return o;
}

const fb = new Float32Array(1), ub = new Uint32Array(fb.buffer);
export function half(v) {
  fb[0] = v; const x = ub[0], s = (x >>> 16) & 0x8000; let e = ((x >>> 23) & 255) - 112;
  if (e <= 0) return s; if (e >= 31) return s | 0x7bff;
  return s | (e << 10) | ((x >>> 13) & 1023);
}
export const packHalf2 = (a, b) => (half(a) | (half(b) << 16)) >>> 0;
export function packOct(d) {
  const l = Math.abs(d[0]) + Math.abs(d[1]) + Math.abs(d[2]) || 1;
  let x = d[0] / l, y = d[1] / l;
  if (d[2] < 0) { const t = x; x = (1 - Math.abs(y)) * (t >= 0 ? 1 : -1); y = (1 - Math.abs(t)) * (y >= 0 ? 1 : -1); }
  const q = v => Math.round(Math.max(-1, Math.min(1, v)) * 32767) & 0xffff;
  return (q(x) | (q(y) << 16)) >>> 0;
}
export function packColor(c) {   // RGB8 + 指数8
  const m = Math.max(c[0], c[1], c[2], 1e-6), e = Math.ceil(Math.log2(m)), s = 2 ** e;
  const q = v => Math.max(0, Math.min(255, Math.round(v / s * 255)));
  return (q(c[0]) | (q(c[1]) << 8) | (q(c[2]) << 16) | ((e + 128) << 24)) >>> 0;
}
