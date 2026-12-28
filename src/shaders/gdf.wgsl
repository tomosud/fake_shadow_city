// 起動時に 1 回: 全部品の MDF を街全体の粗い 1 枚に混ぜる (最小値)
struct GJob { lo: vec4u, n: vec4u, dim: vec4u, org: vec4f };   // org: xyz, ボクセル / dim.w: 部品番号 / n.w: 上限(mm)
@group(0) @binding(0) var<uniform> job: GJob;
@group(0) @binding(1) var<storage, read> occs: array<Occ>;
@group(0) @binding(2) var atlas: texture_3d<f32>;
@group(0) @binding(3) var linear: sampler;
@group(0) @binding(4) var<storage, read_write> acc: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> packed: array<u32>;

@compute @workgroup_size(4, 4, 4) fn splat(@builtin(global_invocation_id) g: vec3u) {
  if (any(g >= job.n.xyz)) { return; }
  let v = job.lo.xyz + g;
  let P = vec4f(job.org.xyz + (vec3f(v) + 0.5) * job.org.w, 1.0);
  let o = occs[job.dim.w];
  let p = vec3f(dot(o.x, P), dot(o.y, P), dot(o.z, P));
  let q = clamp(p, o.lo.xyz, o.lo.xyz + o.size.xyz);
  let uvw = (o.off.xyz + 0.5 + (q - o.lo.xyz) / o.size.xyz * o.dim.xyz) / vec3f(textureDimensions(atlas));
  let d = (textureSampleLevel(atlas, linear, uvw, 0.0).x + length(p - q)) * o.lo.w;
  let cap = f32(job.n.w) * 0.001;
  let e = u32(saturate((d + cap) / (2.0 * cap)) * 65535.0);
  atomicMin(&acc[(v.z * job.dim.y + v.y) * job.dim.x + v.x], e);
}
@compute @workgroup_size(64) fn clear(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x + g.y * 4194240u;
  if (i < arrayLength(&acc)) { atomicStore(&acc[i], 65535u); }
}
@compute @workgroup_size(64) fn pack(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x + g.y * 4194240u;
  if (i * 2u + 1u >= arrayLength(&acc)) { return; }
  let cap = f32(job.n.w) * 0.001;
  let a = f32(atomicLoad(&acc[i * 2u])) / 65535.0 * 2.0 * cap - cap;
  let b = f32(atomicLoad(&acc[i * 2u + 1u])) / 65535.0 * 2.0 * cap - cap;
  packed[i] = pack2x16float(vec2f(a, b));
}
