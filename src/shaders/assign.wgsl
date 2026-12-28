// 起動時に 1 回: マスの表面の 8 点と、その灯がいちばん強く当たる点から候補の灯が本当に見えるかを調べ、灯の順位付けに使う
@group(0) @binding(0) var<uniform> frame: Frame;
@group(3) @binding(0) var<storage, read> samples: array<vec4f>;    // [マス*8*2] 位置, 法線
@group(3) @binding(1) var<storage, read_write> score: array<vec2f>;   // 順位の得点, 面の平均
@group(3) @binding(2) var<storage, read> best: array<vec4f>;       // [枠*2] 位置と葉の印, 法線と有無
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= arrayLength(&score)) { return; }
  let s = slots[i];
  if (s.id == NONE) { score[i] = vec2f(0.0); return; }
  let r = i / SLOTS;
  var sum = 0.0; var mx = 0.0;
  for (var k = 0u; k < 9u; k++) {
    if (k == 8u && best[i * 2u + 1u].w < 0.5) { break; }
    var P: vec3f; var N: vec3f; var leaf: f32;
    if (k < 8u) { let a = (r * 8u + k) * 2u; P = samples[a].xyz; N = samples[a + 1u].xyz; leaf = samples[a + 1u].w; }
    else { P = best[i * 2u].xyz; leaf = best[i * 2u].w; N = best[i * 2u + 1u].xyz; }
    let toL = s.p - P;
    let c = dot(N, toL) / max(length(toL), 1e-4);
    let e = select(saturate(c), saturate(c * 0.6 + 0.4) * 0.7, leaf > 0.5) * lightAtten(s, toL, true);
    if (e <= 1e-7) { continue; }
    let v = e * visibility(s.id, s.p, unpack2x16float(s.cone).y, P, N);
    if (k < 8u) { sum += v; }
    mx = max(mx, v);
  }
  score[i] = vec2f(sum / 8.0 * 0.7 + mx * 0.3, sum / 8.0) * dot(unpackColor(s.color), vec3f(0.3, 0.5, 0.2));
}
