// 先行計算: 低解像度の画面で、そのピクセルのマスが持つ灯だけの遮蔽を解く (1 灯 1 チャンネル)
@group(0) @binding(0) var<uniform> frame: Frame;
@group(2) @binding(0) var depthTex: texture_depth_2d;
@group(2) @binding(1) var idTex: texture_2d<u32>;
@group(2) @binding(2) var nrmTex: texture_2d<f32>;
@group(3) @binding(0) var outVis: texture_storage_2d<rgba8unorm, write>;

// 接触影: 低解像度の距離場でつぶれる細部を、深度の短い探索で足す
fn contact(P: vec3f, N: vec3f, L: vec3f, len: f32, jitter: f32) -> f32 {
  let n = 8;
  let camD = distance(P, frame.cam.xyz);
  for (var i = 0; i < n; i++) {
    let t = (f32(i) + 0.3 + jitter) / f32(n) * len;
    let q = P + N * (0.004 + camD * 0.0012) + L * t;
    let h = frame.viewProj * vec4f(q, 1.0);
    if (h.w <= 0.0) { return 1.0; }
    let uv = vec2f(h.x / h.w * 0.5 + 0.5, 0.5 - h.y / h.w * 0.5);
    if (any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0))) { return 1.0; }
    let px = uv * frame.size.xy;
    let z = textureLoad(depthTex, vec2i(px), 0);
    let S = worldFromDepth(floor(px) + 0.5, z, &frame);
    let gap = distance(q, frame.cam.xyz) - distance(S, frame.cam.xyz);
    if (gap > 0.012 + camD * 0.002 && gap < 0.12 + t * 0.3) { return smoothstep(0.55, 1.0, t / len); }
  }
  return 1.0;
}

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (f32(g.x) >= frame.low.x || f32(g.y) >= frame.low.y) { return; }
  let sc = frame.low.z;
  let fp = min(vec2i(vec2f(g.xy) * sc + floor(sc * 0.5)), vec2i(frame.size.xy) - 1);
  let z = textureLoad(depthTex, fp, 0);
  var out = vec4f(1.0);
  if (z > 0.0) {
    let rid = textureLoad(idTex, fp, 0).x;
    let base = gRid(rid) * SLOTS;
    let N = normalize(textureLoad(nrmTex, fp, 0).xyz * 2.0 - 1.0);
    let P = worldFromDepth(vec2f(fp) + 0.5, z, &frame);
    let K = min(u32(frame.b.x), 4u);
    for (var k = 0u; k < K; k++) {
      let s = slots[base + k];
      if (s.id == NONE) { break; }
      let toL = s.p - P;
      if (dot(toL, toL) > s.r * s.r) { continue; }
      if (dot(N, toL) <= 0.0 && gMat(rid) != 6u) { continue; }
      if (lightAtten(s, toL, true) <= 1e-6) { continue; }
      var v = visibility(s.id, s.p, unpack2x16float(s.cone).y, P, N);
      if (frame.c.w > 0.0 && frame.b.z > 0.5 && v > 0.01) {
        v *= contact(P, N, normalize(toL), min(frame.c.w, length(toL) * 0.6), 0.5);
      }
      out[k] = v;
    }
  }
  textureStore(outVis, g.xy, out);
}
