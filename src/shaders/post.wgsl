struct Post { a: vec4f };   // 露出, にじみ, 表示モード, 1/幅
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@group(0) @binding(2) var bloom: texture_2d<f32>;
@group(0) @binding(3) var depthTex: texture_depth_2d;
@group(0) @binding(4) var<uniform> frame: Frame;
@group(0) @binding(5) var gdf: texture_3d<f32>;
struct FV { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> FV {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var o: FV; o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0); o.uv = vec2f(p.x, 1.0 - p.y); return o;
}
fn tap(uv: vec2f) -> vec3f { return textureSampleLevel(src, samp, uv, 0.0).rgb; }
@fragment fn down(v: FV) -> @location(0) vec4f {
  let t = 1.0 / vec2f(textureDimensions(src));
  var c = tap(v.uv) * 0.5;
  c += (tap(v.uv + vec2f(-t.x, -t.y)) + tap(v.uv + vec2f(t.x, -t.y)) + tap(v.uv + vec2f(-t.x, t.y)) + tap(v.uv + t)) * 0.125;
  return vec4f(min(c, vec3f(60.0)), 1.0);
}
@fragment fn up(v: FV) -> @location(0) vec4f {
  let t = 1.0 / vec2f(textureDimensions(src));
  var c = tap(v.uv) * 0.25;
  c += (tap(v.uv + vec2f(t.x, 0)) + tap(v.uv - vec2f(t.x, 0)) + tap(v.uv + vec2f(0, t.y)) + tap(v.uv - vec2f(0, t.y))) * 0.125;
  c += (tap(v.uv + t) + tap(v.uv - t) + tap(v.uv + vec2f(t.x, -t.y)) + tap(v.uv + vec2f(-t.x, t.y))) * 0.0625;
  return vec4f(c * 0.85, 1.0);
}
fn tone(x: vec3f) -> vec3f {
  let a = x * (2.51 * x + 0.03); let b = x * (2.43 * x + 0.59) + 0.14;
  return pow(saturate(a / b), vec3f(1.0 / 2.2));
}
fn gd(p: vec3f) -> f32 {
  let uvw = (p - frame.gdfMin.xyz) / (frame.gdfDim.xyz * frame.gdfMin.w);
  if (any(uvw < vec3f(0.0)) || any(uvw > vec3f(1.0))) { return frame.gdfDim.w; }
  return textureSampleLevel(gdf, samp, uvw, 0.0).x;
}
@fragment fn final_(v: FV) -> @location(0) vec4f {
  let px = vec2i(v.pos.xy);
  let view = frame.low.w;
  let z = textureLoad(depthTex, px, 0);
  let h0 = frame.invViewProj * vec4f(v.uv.x * 2.0 - 1.0, 1.0 - v.uv.y * 2.0, 0.5, 1.0);
  let rd = normalize(h0.xyz / h0.w - frame.cam.xyz);
  if (view == 6.0) {
    // 粗い距離場 (GDF) だけで街を描く
    var t = 0.1; var d = 0.0;
    for (var i = 0; i < 160; i++) { d = gd(frame.cam.xyz + rd * t); if (d < 0.02 || t > 400.0) { break; } t += max(d, 0.03); }
    if (t > 400.0 || d > 0.2) { return vec4f(0.02, 0.03, 0.05, 1.0); }
    let p = frame.cam.xyz + rd * t; let e = vec2f(frame.gdfMin.w * 0.5, 0.0);
    let n = normalize(vec3f(gd(p + e.xyy) - gd(p - e.xyy), gd(p + e.yxy) - gd(p - e.yxy), gd(p + e.yyx) - gd(p - e.yyx)) + 1e-5);
    return vec4f((n * 0.5 + 0.5) * exp(-t * 0.006), 1.0);
  }
  var c = tap(v.uv);
  if (z <= 0.0) {
    let up = saturate(rd.y);
    c += mix(vec3f(0.020, 0.024, 0.040), vec3f(0.004, 0.007, 0.018), sqrt(up)) * (0.6 + frame.a.y * 4.0);
  }
  if (view >= 2.0 && view <= 5.0) { return vec4f(pow(saturate(c * frame.a.x), vec3f(1.0 / 2.2)), 1.0); }
  c = mix(c, textureSampleLevel(bloom, samp, v.uv, 0.0).rgb, 0.07);
  return vec4f(tone(c * frame.a.x), 1.0);
}
@fragment fn fxaa(v: FV) -> @location(0) vec4f {
  let t = 1.0 / vec2f(textureDimensions(src)); let L = vec3f(0.299, 0.587, 0.114);
  let m = tap(v.uv);
  let nw = dot(tap(v.uv + vec2f(-0.5, -0.5) * t), L); let ne = dot(tap(v.uv + vec2f(0.5, -0.5) * t), L);
  let sw = dot(tap(v.uv + vec2f(-0.5, 0.5) * t), L); let se = dot(tap(v.uv + vec2f(0.5, 0.5) * t), L);
  let lm = dot(m, L); let mn = min(lm, min(min(nw, ne), min(sw, se))); let mx = max(lm, max(max(nw, ne), max(sw, se)));
  if (mx - mn < max(0.03, mx * 0.08)) { return vec4f(m, 1.0); }
  var d = vec2f((sw + se) - (nw + ne), (nw + sw) - (ne + se));
  let r = 1.0 / (min(abs(d.x), abs(d.y)) + max((nw + ne + sw + se) * 0.03, 0.008));
  d = clamp(d * r, vec2f(-8.0), vec2f(8.0)) * t;
  let a = 0.5 * (tap(v.uv + d * (1.0 / 3.0 - 0.5)) + tap(v.uv + d * (2.0 / 3.0 - 0.5)));
  let b = a * 0.5 + 0.25 * (tap(v.uv - d * 0.5) + tap(v.uv + d * 0.5));
  let lb = dot(b, L);
  return vec4f(select(b, a, lb < mn || lb > mx), 1.0);
}
