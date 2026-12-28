@group(1) @binding(0) var<storage, read> slots: array<Slot>;
@group(1) @binding(1) var<storage, read> occs: array<Occ>;
@group(1) @binding(2) var<storage, read> lists: array<u32>;
@group(1) @binding(3) var<storage, read> lights: array<Slot>;
@group(1) @binding(4) var atlas: texture_3d<f32>;
@group(1) @binding(5) var gdf: texture_3d<f32>;
@group(1) @binding(6) var linear: sampler;

var<private> gSteps: f32 = 0.0;   // 表示用: 距離場を引いた回数
var<private> gBoxes: f32 = 0.0;   // 表示用: 箱の判定の回数

// 部品 1 個の MDF を、光源を底とする円錐でたどる。戻り値は (距離 / 円錐の半径) の最小で -1..1
fn traceOcc(o: Occ, P: vec3f, D: vec3f, tmin: f32, tmax: f32, src: f32, dist: f32, limit: f32) -> f32 {
  let scale = o.lo.w;
  let ro = vec3f(dot(o.x, vec4f(P, 1.0)), dot(o.y, vec4f(P, 1.0)), dot(o.z, vec4f(P, 1.0)));
  let rd = vec3f(dot(o.x.xyz, D), dot(o.y.xyz, D), dot(o.z.xyz, D));
  let lo = o.lo.xyz; let hi = lo + o.size.xyz;
  let inv = 1.0 / select(rd, vec3f(1e-7), abs(rd) < vec3f(1e-7));
  let a = (lo - src - ro) * inv; let b = (hi + src - ro) * inv;
  let n = min(a, b); let f = max(a, b);
  var t = max(max(n.x, n.y), max(n.z, tmin));
  let t1 = min(min(f.x, f.y), min(f.z, tmax));
  if (t >= t1) { return limit; }   // 箱に当たらない部品は、それまでの結果を変えない
  let inset = o.dim.xyz / o.size.xyz;
  let asize = vec3f(textureDimensions(atlas));
  var res = limit;
  let minStep = max(0.02, o.size.w * 0.3);
  let steps = i32(frame.b.y);
  var prev = 1e9; var h = 0.0;
  for (var i = 0; i < steps; i++) {
    let p = ro + rd * t;
    let q = clamp(p, lo, hi);
    let uvw = (o.off.xyz + 0.5 + (q - lo) * inset) / asize;
    let d = (textureSampleLevel(atlas, linear, uvw, 0.0).x + length(p - q)) * scale;
    gSteps += 1.0;
    let w = max(src * t / dist, 0.004);
    var r = d / w;
    if (d > 0.0 && prev < 1e8 && prev > 0.0) {
      // 前後 2 つの球の交わりから最接近点を推定する (Aaltonen)。歩幅 h が直前の距離と違うときも成り立つ形
      let y = (h * h - prev * prev + d * d) / (2.0 * h);
      if (y > 0.0 && y < min(h, d)) { r = min(r, sqrt(d * d - y * y) / max(src * (t - y) / dist, 0.004)); }
    }
    prev = d;
    res = min(res, r);
    if (res <= -1.0) { return -1.0; }
    h = max(abs(d), minStep); t += h;
    if (t >= t1) { break; }
  }
  return res;
}

fn sampleGdf(p: vec3f) -> f32 {
  let uvw = (p - frame.gdfMin.xyz) / (frame.gdfDim.xyz * frame.gdfMin.w);
  if (any(uvw < vec3f(0.0)) || any(uvw > vec3f(1.0))) { return frame.gdfDim.w; }
  return textureSampleLevel(gdf, linear, uvw, 0.0).x;
}

// 街全体を 1 枚に混ぜた粗い距離場 (GDF)。UE の通常マテリアルで引けるものに相当
fn traceGdf(P: vec3f, D: vec3f, tmin: f32, tmax: f32, src: f32, dist: f32, steps: i32) -> f32 {
  var t = tmin; var res = 1.0;
  let vox = frame.gdfMin.w;
  for (var i = 0; i < steps; i++) {
    if (t >= tmax) { break; }
    let d = sampleGdf(P + D * t);
    gSteps += 1.0;
    let w = max(src * t / dist, 0.02);
    res = min(res, d / w);
    if (res <= -1.0) { return -1.0; }
    t += max(abs(d), vox * 0.35);
  }
  return res;
}

fn penumbra(r: f32) -> f32 {
  let x = clamp(r, -1.0, 1.0);
  return 0.25 * (1.0 + x) * (1.0 + x) * (2.0 - x);
}

// ライト 1 灯の見え具合。届く範囲の遮蔽物の表だけを調べる
fn visibility(id: u32, Lp: vec3f, srcIn: f32, P0: vec3f, N: vec3f) -> f32 {
  let mode = frame.b.z;
  if (mode < 0.5) { return 1.0; }
  let bias = frame.a.w;
  let src = max(srcIn * frame.b.w, 0.01);
  let P = P0 + N * bias;
  let toL = Lp - P; let dist = length(toL); let D = toL / dist;
  if (mode > 1.5) {
    let v = frame.gdfMin.w;
    let Q = P0 + N * v * 0.75;
    let l2 = Lp - Q; let d2 = length(l2);
    return penumbra(traceGdf(Q, l2 / d2, v * 0.5, d2 - v * 1.2, src, d2, 24));
  }
  let base = lightId(id) * LIST;
  let count = lists[base];
  var res = 1.0;
  for (var i = 1u; i <= count; i++) {
    gBoxes += 1.0;
    res = traceOcc(occs[lists[base + i]], P, D, bias, dist - 0.02, src, dist, res);
    if (res <= -1.0) { break; }
  }
  return penumbra(res);
}
