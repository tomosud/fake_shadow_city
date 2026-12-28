// 下描き (深度・法線・番号) と、マテリアル内ライティングの本描き
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> insts: array<Inst>;
@group(0) @binding(2) var<storage, read> floorGrid: array<vec2u>;   // [列 * 4 階] 受け手の番号, その階の上端の高さ

@group(2) @binding(0) var depthTex: texture_depth_2d;
@group(2) @binding(1) var idTex: texture_2d<u32>;
@group(2) @binding(2) var nrmTex: texture_2d<f32>;
@group(2) @binding(3) var visTex: texture_2d<f32>;
@group(2) @binding(4) var glossTex: texture_2d<f32>;

struct VOut {
  @invariant @builtin(position) pos: vec4f,
  @location(0) P: vec3f,
  @location(1) N: vec3f,
  @location(2) color: vec3f,
  @location(3) @interpolate(flat) rid: u32,
  @location(4) @interpolate(flat) mat: u32,
  @location(5) @interpolate(flat) flags: u32,
  @location(6) @interpolate(flat) seed: f32,
};

@vertex fn vs(@builtin(instance_index) ii: u32, @location(0) p: vec3f, @location(1) nm: vec4i,
              @location(2) c: vec4f, @location(3) cell: u32) -> VOut {
  let o = insts[ii];
  var v: VOut;
  let h = vec4f(p, 1.0);
  v.P = vec3f(dot(o.x, h), dot(o.y, h), dot(o.z, h));
  let n = vec3f(nm.xyz) / 127.0;
  v.N = normalize(vec3f(dot(o.x.xyz, n), dot(o.y.xyz, n), dot(o.z.xyz, n)));
  v.pos = frame.viewProj * vec4f(v.P, 1.0);
  v.color = c.rgb * c.rgb * (c.rgb * 0.305306011 + 0.682171111) + c.rgb * 0.012522878;
  v.rid = o.receiver + cell;
  v.mat = u32(nm.w);
  v.flags = o.flags;
  v.seed = o.seed;
  return v;
}

// 床は部品ではなく、世界座標の 4 m 格子からライトを引く
fn onGrid(v: VOut, N: vec3f) -> bool { return (v.flags & 16u) != 0u && frame.d.y > 0.5 && N.y >= 0.7; }
fn cellAt(cell: vec2f, y: f32) -> u32 {
  let c = cell - frame.floor.xy;
  if (any(c < vec2f(0.0)) || any(c >= frame.floor.zw)) { return NONE; }
  let k = (u32(c.y) * u32(frame.floor.z) + u32(c.x)) * 4u;
  for (var i = 0u; i < 4u; i++) {
    let e = floorGrid[k + i];
    if (e.x == NONE) { break; }
    if (y <= bitcast<f32>(e.y)) { return e.x; }
  }
  return NONE;
}
// 画素ごとに決まった 0..1 の値 2 つ (Interleaved Gradient Noise の向き違い)
fn dither2(px: vec2f) -> vec2f {
  let p = floor(px);
  return fract(52.9829189 * fract(vec2f(dot(p, vec2f(0.06711056, 0.00583715)), dot(p, vec2f(0.00583715, 0.06711056)) + 0.37)) + frame.d.w);   // d.w の小数部で模様を変えられる (時間方向の平均を試すとき用)
}
// マス c の灯の表で、この灯が何番目か。無ければ SLOTS (そのマスからは見えない灯)
fn rankIn(c: u32, id: u32) -> u32 {
  for (var m = 0u; m < SLOTS - 1u; m++) {
    let q = slots[c * SLOTS + m].id;
    if (q == NONE) { break; }
    if (lightId(q) == id) { return m; }
  }
  return SLOTS;
}
fn receiverOf(v: VOut, N: vec3f) -> u32 {
  if (!onGrid(v, N)) { return v.rid; }
  if (frame.d.w > 0.5) {   // 引く位置を ±2 m ずらす。平均すると、隣り合う 4 マスを距離で混ぜたのと同じになる
    let r = cellAt(floor(v.P.xz / 4.0 + dither2(v.pos.xy) - 0.5), v.P.y);
    if (r != NONE) { return r; }
  }
  let r = cellAt(floor(v.P.xz / 4.0), v.P.y);
  return select(r, v.rid, r == NONE);
}

struct GOut { @location(0) id: u32, @location(1) n: vec4f };

// 濡れた路面: 水たまりほど粗さが小さい
fn wetRough(P: vec3f, mat: u32, wet: f32) -> f32 {
  let dry = select(0.75, 0.9, mat == 3u);
  if (mat != 3u && mat != 4u && mat != 8u) { return dry; }
  let n = vnoise(P.xz * 0.55) * 0.6 + vnoise(P.xz * 2.3 + 7.0) * 0.4;
  let puddle = smoothstep(0.45, 0.72, n);
  let damp = mix(0.42, 0.13, puddle);
  return mix(dry, damp, wet);
}
// 路面だけ、さざ波の分を法線に入れておく
fn rippled(P: vec3f, N: vec3f, mat: u32) -> vec3f {
  if ((mat != 3u && mat != 4u && mat != 8u) || N.y < 0.8 || frame.c.y <= 0.0) { return N; }
  let k = 0.05 / (1.0 + distance(P, frame.cam.xyz) * 0.15);
  return normalize(N + vec3f(vnoise(P.xz * 9.0) - 0.5, 0.0, vnoise(P.zx * 9.0 + 31.0) - 0.5) * k);
}

@fragment fn fsPre(v: VOut, @builtin(front_facing) ff: bool) -> GOut {
  var g: GOut;
  let N = select(-1.0, 1.0, ff) * normalize(v.N);
  g.id = receiverOf(v, N) | (v.mat << 18u) | (u32(wetRough(v.P, v.mat, frame.c.y * step(0.8, N.y)) * 1023.0) << 22u);
  g.n = vec4f(rippled(v.P, N, v.mat) * 0.5 + 0.5, 1.0);
  return g;
}


fn ggxSphere(s: Slot, P: vec3f, N: vec3f, V: vec3f, rough: f32, F0: vec3f) -> vec3f {
  // 代表点法: 鏡の向きにいちばん近い球の上の点を光源とみなす
  let src = unpack2x16float(s.cone).y * frame.b.w;
  let toL = s.p - P; let R = reflect(-V, N);
  let c2r = dot(toL, R) * R - toL;
  let near = toL + c2r * saturate(src / max(length(c2r), 1e-4));
  let L = normalize(near); let H = normalize(L + V);
  let nl = saturate(dot(N, L)); let nv = max(dot(N, V), 0.02); let nh = saturate(dot(N, H)); let vh = saturate(dot(V, H));
  let a = max(rough * rough, 0.012);
  let a1 = saturate(a + src / (3.0 * length(toL)));
  let d = nh * nh * (a * a - 1.0) + 1.0;
  let D = a * a / (PI * d * d) * (a / a1) * (a / a1);
  let k = a * 0.5;
  let G = 0.25 / ((nl * (1.0 - k) + k) * (nv * (1.0 - k) + k));
  let F = F0 + (1.0 - F0) * pow(1.0 - vh, 5.0);
  return D * G * F * nl;
}

fn litWindow(v: VOut, N: vec3f) -> vec3f {
  // 窓明かり (発光だけ。周りは照らさない)
  var h: f32; var tone: f32;
  if ((v.flags & 1u) != 0u) { h = 0.05; tone = v.seed; }
  else if ((v.flags & 2u) != 0u) { h = v.seed; tone = fract(v.seed * 17.3); }
  else {
    let c = floor(vec3f(v.P.x * 0.31, v.P.y * 0.294, v.P.z * 0.31) + N * 0.02);
    h = hash31(c + v.seed * 91.0); tone = fract(h * 23.7);
  }
  let on = step(h, 0.30);
  let col = select(vec3f(1.0, 0.66, 0.36), vec3f(0.80, 0.92, 1.0), tone > 0.62);
  return col * on * mix(0.10, 0.45, fract(h * 57.0));
}

fn heat(x: f32) -> vec3f {
  let t = saturate(x);
  return saturate(vec3f(t * 3.0 - 1.4, 1.6 - abs(t * 3.2 - 1.6), 1.4 - t * 3.0)) * step(0.001, t);
}

@fragment fn fsMain(v: VOut, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
  let N = normalize(v.N) * select(-1.0, 1.0, ff);
  let toV = frame.cam.xyz - v.P; let camDist = length(toV); let V = toV / camDist;
  let view = u32(frame.low.w);
  let K = u32(frame.b.x);
  let rid = receiverOf(v, N); let base = rid * SLOTS;
  var albedo = v.color;
  if (view == 1u || view == 2u) { albedo = vec3f(0.5); }
  let isGround = v.mat == 3u || v.mat == 4u || v.mat == 8u;
  var rough = wetRough(v.P, v.mat, frame.c.y * step(0.8, N.y));
  var F0 = vec3f(0.04);
  if (isGround) { albedo *= mix(1.0, 0.62, frame.c.y); F0 = vec3f(0.03); }
  if (v.mat == 1u) { rough = 0.16; F0 = vec3f(0.08); albedo *= 0.5; }
  if (v.mat == 5u) { rough = 0.38; F0 = vec3f(0.18); }
  if (v.mat == 7u) { rough = 0.24; F0 = vec3f(0.05); }
  if (v.mat == 9u) { rough = 0.35; }

  // 画面に先に解いた遮蔽を読む。番号の合う近所だけを使い、無ければその場でたどる
  let pre = frame.c.z > 0.5 && K <= 4u;
  var ids = vec4u(NONE); var visSum = vec4f(0.0); var visW = vec4f(0.0);
  let glossy = isGround && frame.c.x > 1.5 && N.y > 0.8 && view == 0u;
  var gloss = vec3f(0.0); var glossW = 0.0;
  if (pre || glossy) {
    for (var k = 0u; k < min(K, 4u); k++) { ids[k] = lightId(slots[base + k].id); }
    let sc = frame.low.z;
    let q = v.pos.xy / sc - 0.5; let q0 = floor(q); let fr = q - q0;
    let zt = 0.02 + camDist * 0.01;
    for (var j = 0; j < 4; j++) {
      let o = vec2f(f32(j & 1), f32(j >> 1));
      let lp = vec2i(clamp(q0 + o, vec2f(0.0), frame.low.xy - 1.0));
      let fp = min(vec2i(vec2f(lp) * sc + floor(sc * 0.5)), vec2i(frame.size.xy) - 1);
      let z = textureLoad(depthTex, fp, 0);
      let gid = gRid(textureLoad(idTex, fp, 0).x);
      let n2 = textureLoad(nrmTex, fp, 0).xyz * 2.0 - 1.0;
      let P2 = worldFromDepth(vec2f(fp) + 0.5, z, &frame);
      let bw = mix(1.0 - fr.x, fr.x, o.x) * mix(1.0 - fr.y, fr.y, o.y) + 0.02;
      let w = bw * step(abs(dot(P2 - v.P, N)), zt) * step(0.85, dot(n2, N)) * step(1e-7, z);
      if (w <= 0.0) { continue; }
      if (glossy) { gloss += textureLoad(glossTex, lp, 0).rgb * w; glossW += w; }
      if (!pre) { continue; }
      let vis = textureLoad(visTex, lp, 0);
      if (gid == rid) { visSum += vis * w; visW += vec4f(w); }
      else {
        for (var k = 0u; k < K; k++) {
          if (ids[k] == 0xffffu) { continue; }
          for (var m = 0u; m < K; m++) {
            if (lightId(slots[gid * SLOTS + m].id) == ids[k]) { visSum[k] += vis[m] * w; visW[k] += w; }
          }
        }
      }
    }
  }

  var diff = vec3f(0.0); var spec = gloss / max(glossW, 1e-4); var dbg = vec2f(1.0); var used = 0.0; var refill = 0.0;
  let KF = min(K + u32(frame.d.x), SLOTS - 1u);
  // 床のマスの補間: 隣り合う 4 マスと重み。影を追う灯は、それを持つマスの重みだけ残す
  var nb = vec4u(NONE); var nw = vec4f(0.0); var own = vec4u(NONE);
  let blend = frame.d.z > 0.5 && K <= 4u && onGrid(v, N);
  if (blend) {
    let g = v.P.xz / 4.0 - 0.5; let g0 = floor(g); let f = g - g0;
    for (var i = 0u; i < 4u; i++) {
      let o = vec2f(f32(i & 1u), f32(i >> 1u));
      nb[i] = cellAt(g0 + o, v.P.y);
      if (nb[i] != NONE) { nw[i] = mix(1.0 - f.x, f.x, o.x) * mix(1.0 - f.y, f.y, o.y); }
    }
    nw /= max(dot(nw, vec4f(1.0)), 1e-4);
    for (var k = 0u; k < K; k++) { if (slots[base + k].id != NONE) { own[k] = lightId(slots[base + k].id); } }
    for (var i = 0u; i < 4u; i++) {
      if (nw[i] <= 0.0) { continue; }
      let nbase = nb[i] * SLOTS;
      if (frame.d.x > 0.0) { diff += unpackColor(slots[nbase + SLOTS - 1u].color) * (frame.a.z * nw[i]); }
      for (var k = 0u; k < KF; k++) {
        let s = slots[nbase + k];
        if (s.id == NONE) { break; }
        if (any(own == vec4u(lightId(s.id)))) { continue; }
        let toL = s.p - v.P; let nl = saturate(dot(N, toL) / length(toL));
        let att = lightAtten(s, toL, true);
        if (nl * att <= 1e-6 || rankIn(rid, lightId(s.id)) == SLOTS) { continue; }   // こちらのマスから見えない灯は混ぜない (壁の向こうの灯が漏れる)
        let E = unpackColor(s.color) * (att * select(bakedVis(s.id), 1.0, frame.b.z < 0.5) * nw[i] * frame.a.z);
        diff += E * nl;
        if (frame.c.x > 0.5 && !(isGround && frame.c.x > 1.5)) { spec += E * ggxSphere(s, v.P, N, V, rough, F0); }
      }
    }
  }
  if (!blend && KF == 4u && frame.d.x > 0.0) { diff += unpackColor(slots[base + SLOTS - 1u].color) * frame.a.z; }
  for (var k = 0u; k < select(KF, K, blend); k++) {
    let s = slots[base + k];
    if (s.id == NONE) { break; }
    used += step(f32(k) + 0.5, f32(K));
    let toL = s.p - v.P;
    let nl = dot(N, toL) / length(toL);
    let wrap = select(saturate(nl), saturate(nl * 0.6 + 0.4) * 0.7, v.mat == 6u);
    let att = lightAtten(s, toL, true);
    if (wrap * att <= 1e-6) { if (k < 2u) { dbg[k] = 0.0; } continue; }
    var vis = 1.0;
    if (k >= K) { vis = select(bakedVis(s.id), 1.0, frame.b.z < 0.5); }
    else if (pre && visW[k] > 0.04) { vis = visSum[k] / visW[k]; }
    else {
      vis = visibility(s.id, s.p, unpack2x16float(s.cone).y, v.P, N);
      refill = 1.0;
    }
    var share = 1.0;
    if (blend) {
      share = 0.0;
      for (var i = 0u; i < 4u; i++) {
        if (nw[i] <= 0.0) { continue; }
        let m = rankIn(nb[i], own[k]);
        if (m < KF || m == SLOTS) { share += nw[i]; }   // 平均の光に入っている分だけ引く。隣が知らない灯はそのまま残す
      }
    }
    let E = unpackColor(s.color) * (att * vis * share * frame.a.z);
    diff += E * wrap;
    if (k < 2u) { dbg[k] = vis; }
    if (frame.c.x > 0.5 && !(isGround && frame.c.x > 1.5) && v.mat != 6u) {
      spec += E * ggxSphere(s, v.P, N, V, rough, F0);
    }
  }

  if (view == 2u) { return vec4f(select(vec3f(0.02), vec3f(dbg, 0.15), used > 0.0), 1.0) / frame.a.x; }
  if (view == 3u) {
    let h = f32(rid);
    let c = vec3f(fract(h * 0.6180), fract(h * 0.7548), fract(h * 0.5698));
    return vec4f(mix(vec3f(0.04), c, 0.12 + 0.38 * min(used, 2.0)), 1.0) / frame.a.x;
  }
  if (view == 4u) { return vec4f(heat((gSteps + gBoxes * 0.25) / 96.0), 1.0) / frame.a.x; }
  if (view == 5u) { return vec4f(vec3f(0.06) + vec3f(1.0, 0.15, 0.05) * refill, 1.0) / frame.a.x; }

  var amb = frame.a.y * mix(vec3f(0.35, 0.40, 0.55), vec3f(0.55, 0.70, 1.0), N.y * 0.5 + 0.5);
  var out = albedo / PI * (diff + amb) + spec;
  if (view != 1u) {
    if (v.mat == 2u) { out += v.color * 5.0; }
    if (v.mat == 9u) { out += v.color * 1.5 + 0.02; }
    if (v.mat == 1u && (v.flags & 4u) == 0u) { out += litWindow(v, N); }
    let fog = 1.0 - exp(-max(camDist - 30.0, 0.0) * 0.0016);
    out = mix(out, vec3f(0.012, 0.017, 0.032) * (0.6 + frame.a.y * 4.0), fog);
  }
  return vec4f(out, 1.0);
}
