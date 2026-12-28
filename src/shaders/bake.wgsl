// 起動時に 1 回: 部品の三角形から低解像度の符号つき距離を作る (総当たり + 巻き数で内外)
struct Job { first: u32, count: u32, aw: u32, ah: u32, off: vec4u, dim: vec4u, lo: vec4f, step: vec4f };
@group(0) @binding(0) var<uniform> job: Job;
@group(0) @binding(1) var<storage, read> verts: array<f32>;   // 6 語 1 頂点
@group(0) @binding(2) var<storage, read> index: array<u32>;
@group(0) @binding(3) var<storage, read_write> outD: array<u32>;

fn vert(i: u32) -> vec3f { let k = index[i] * 6u; return vec3f(verts[k], verts[k + 1u], verts[k + 2u]); }
fn dot2(v: vec3f) -> f32 { return dot(v, v); }

fn dist(p: vec3f) -> f32 {
  var best = 1e20; var wind = 0.0;
  for (var t = 0u; t < job.count; t += 3u) {
    let a = vert(job.first + t); let b = vert(job.first + t + 1u); let c = vert(job.first + t + 2u);
    let ba = b - a; let cb = c - b; let ac = a - c;
    let pa = p - a; let pb = p - b; let pc = p - c;
    let n = cross(ba, ac);
    let nn = dot(n, n);
    if (nn < 1e-16) { continue; }
    let inside = sign(dot(cross(ba, n), pa)) + sign(dot(cross(cb, n), pb)) + sign(dot(cross(ac, n), pc)) < 2.0;
    if (inside) {
      best = min(best, min(min(dot2(ba * saturate(dot(ba, pa) / dot2(ba)) - pa),
                               dot2(cb * saturate(dot(cb, pb) / dot2(cb)) - pb)),
                               dot2(ac * saturate(dot(ac, pc) / dot2(ac)) - pc)));
    } else { best = min(best, dot(n, pa) * dot(n, pa) / nn); }
    let la = length(pa); let lb = length(pb); let lc = length(pc);
    let num = dot(pa, cross(pb, pc));
    let den = la * lb * lc + dot(pa, pb) * lc + dot(pb, pc) * la + dot(pc, pa) * lb;
    wind += 2.0 * atan2(num, den);
  }
  return sqrt(best) * select(1.0, -1.0, abs(wind) > 2.0 * 3.14159265);
}

@compute @workgroup_size(4, 4, 4) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x * 2u >= job.dim.x || g.y >= job.dim.y || g.z >= job.dim.z) { return; }
  let q = vec3f(f32(g.x * 2u), f32(g.y), f32(g.z));
  let d0 = dist(job.lo.xyz + q * job.step.xyz);
  let d1 = dist(job.lo.xyz + (q + vec3f(1, 0, 0)) * job.step.xyz);
  let o = job.off.xyz + vec3u(g.x * 2u, g.y, g.z);
  outD[(o.z * job.ah + o.y) * (job.aw / 2u) + o.x / 2u] = pack2x16float(vec2f(d0, d1));
}
