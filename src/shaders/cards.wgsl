// 濡れた路面の映り込み (低解像度の画面に先に描き、マテリアルで読む)。灯ごとに「反射の伸びる範囲」だけを覆う帯を地面に置き、その中だけ GGX を計算して足す。
// 2 灯の枠と届く半径に縛られないので、遠くの灯の長い映り込みが出る
@group(0) @binding(0) var<uniform> frame: Frame;
@group(2) @binding(0) var depthTex: texture_depth_2d;
@group(2) @binding(1) var idTex: texture_2d<u32>;
@group(2) @binding(2) var nrmTex: texture_2d<f32>;
@group(3) @binding(0) var hmap: texture_2d<f32>;

const SEG = 10u;
const TILT = 0.30;     // 半ベクトルの傾きの上限 (tan)

struct CV { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) id: u32 };

fn ground(p: vec2f) -> f32 {
  let d = vec2f(textureDimensions(hmap));
  let q = clamp((p - frame.hmap.xy) * frame.hmap.zw * d, vec2f(0.0), d - 1.0);
  return textureLoad(hmap, vec2i(q), 0).x;
}

@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> CV {
  var o: CV; o.id = ii; o.pos = vec4f(0.0, 0.0, -1.0, 1.0);
  let s = lights[ii];
  let toC = frame.cam.xz - s.p.xz; let D = length(toC);
  let hl = s.p.y - ground(s.p.xz);
  let hc = frame.cam.y - ground(frame.cam.xz);
  if (s.r <= 0.0 || D < 0.5 || D > 160.0 || hl < 0.05 || hl > 20.0 || hc < 0.05 || hc > 60.0) { return o; }
  let u = toC / D; let th = atan(TILT);
  // 半ベクトルの傾き f(x) = (atan(hl/x) - atan(hc/(D-x))) / 2 が +th と -th になる 2 点を二分法で
  var r = vec2f(0.0);
  for (var e = 0; e < 2; e++) {
    let want = select(-th, th, e == 0);
    var a = 0.0; var b = D;
    for (var i = 0; i < 14; i++) {
      let m = (a + b) * 0.5;
      let f = 0.5 * (atan2(hl, m) - atan2(hc, D - m));
      if (f > want) { a = m; } else { b = m; }
    }
    r[e] = (a + b) * 0.5;
  }
  // 建物の陰にある灯はここで落とす: 帯の手前・中央・奥から粗い距離場で灯を見る
  var seen = frame.b.z < 0.5;
  for (var i = 0; i < 3 && !seen; i++) {
    let x = mix(r.x, r.y, 0.1 + 0.4 * f32(i)); let g = s.p.xz + u * x;
    let P = vec3f(g.x, ground(g) + frame.gdfMin.w, g.y); let L = s.p - P; let dl = length(L);
    seen = traceGdf(P, L / dl, 0.2, dl - max(s.r * 0.5, frame.gdfMin.w * 1.5), 1.0, dl, 14) > -1.0;
  }
  if (!seen) { return o; }
  let t = f32(vi / 2u) / f32(SEG); let side = f32(vi & 1u) * 2.0 - 1.0;
  let x = mix(r.x, r.y, t);
  let dl = sqrt(x * x + hl * hl); let dc = sqrt((D - x) * (D - x) + hc * hc);
  let w = TILT * (hl / dl + hc / dc) / (1.0 / dl + 1.0 / dc) + unpack2x16float(s.cone).y;
  let c = s.p.xz + u * x;
  let q = c + vec2f(-u.y, u.x) * w * side;
  o.pos = frame.viewProj * vec4f(q.x, ground(c) + 0.05, q.y, 1.0);
  o.uv = vec2f(side, t * 2.0 - 1.0);
  return o;
}

@fragment fn fs(v: CV) -> @location(0) vec4f {
  let sc = frame.low.z;
  let px = min(vec2i(floor(v.pos.xy) * sc + floor(sc * 0.5)), vec2i(frame.size.xy) - 1);
  let id = textureLoad(idTex, px, 0).x; let mat = gMat(id);
  if (mat != 3u && mat != 4u && mat != 8u) { discard; }
  let z = textureLoad(depthTex, px, 0);
  let P = worldFromDepth(vec2f(px) + 0.5, z, &frame);
  let N = normalize(textureLoad(nrmTex, px, 0).xyz * 2.0 - 1.0);
  if (N.y < 0.8) { discard; }
  let s = lights[v.id];
  let V = normalize(frame.cam.xyz - P);
  let rough = gRough(id);
  let toL = s.p - P; let dist = length(toL);
  var c = unpackColor(s.color) * lightAtten(s, toL, false) * frame.a.z * ggxSphere(s, P, N, V, rough, vec3f(0.03));
  let f = saturate((1.0 - abs(v.uv)) * 2.5);
  c *= f.x * f.y;
  if (dot(c, vec3f(1.0)) * frame.a.x < 0.005) { discard; }
  var vis = visibility(s.id & 0x7fffffffu, s.p, unpack2x16float(s.cone).y, P, N);
  if (vis > 0.01 && dist > s.r && frame.b.z > 0.5) {
    let g = frame.gdfMin.w;
    vis *= penumbra(traceGdf(P + N * g, toL / dist, g, dist - s.r * 0.8, 0.2, dist, 20));
  }
  return vec4f(c * vis, 0.0);
}

// ---- 灯そのもの
struct BV { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) c: vec3f };
@vertex fn vsBulb(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> BV {
  let s = lights[ii];
  var o: BV; o.pos = vec4f(0.0, 0.0, -1.0, 1.0);
  let all = frame.low.w == 7.0;
  if (s.r <= 0.0 || ((s.id >> 31u) == 0u && !all)) { return o; }
  let q = vec2f(f32(vi & 1u), f32(vi >> 1u)) * 2.0 - 1.0;
  let d = distance(s.p, frame.cam.xyz);
  let real = clamp(unpack2x16float(s.cone).y * 0.7, 0.03, 0.2);
  let rad = max(real, d * 0.0016) * select(1.0, 1.6, all);
  let toward = (frame.cam.xyz - s.p) / d * min(rad + 0.05, d * 0.5);
  o.pos = frame.viewProj * vec4f(s.p + toward + (frame.camRight.xyz * q.x + frame.camUp.xyz * q.y) * rad, 1.0);
  o.uv = q;
  let c = unpackColor(s.color);
  o.c = c / max(max(c.x, c.y), c.z) * 9.0 * min(1.0, (real * real) / (rad * rad) * 2.0 + 0.1);
  return o;
}
@fragment fn fsBulb(v: BV) -> @location(0) vec4f {
  let r = dot(v.uv, v.uv);
  if (r > 1.0) { discard; }
  return vec4f(v.c * (1.0 - r * r), 0.0);
}
