// 共通の型と、低解像度メッシュ距離場 (MDF) のコーントレース

struct Frame {
  viewProj: mat4x4f,
  invViewProj: mat4x4f,
  cam: vec4f,      // xyz, 時間
  size: vec4f,     // 幅, 高さ, 1/幅, 1/高さ
  low: vec4f,      // 低解像度の幅, 高さ, 縮小率, 表示モード
  a: vec4f,        // 露出, 環境光, ライトの明るさ, バイアス(m)
  b: vec4f,        // 1 マスの灯数, 最大歩数, 影の方式(0 なし 1 MDF 2 GDF), 光源の大きさ
  c: vec4f,        // スペキュラー(0/1/2), 濡れ, 画面に先行計算(0/1), 接触影の長さ(m)
  camRight: vec4f,
  camUp: vec4f,
  gdfMin: vec4f,   // xyz, ボクセルの大きさ
  gdfDim: vec4f,   // xyz, 距離の上限
  hmap: vec4f,     // 地面の高さマップ: x0, z0, 1/幅(m), 1/奥行(m)
  d: vec4f,        // 影なしで足す灯数, 床を 4 m 格子で引く(0/1), マスの補間(0/1), マス選びのディザ(0/1)
  floor: vec4f,    // 床の格子: 先頭のマス x, z, マス数 x, z
};

// 1 灯 = 32 byte = float 8 個。2 灯で 16 個なので UE の Custom Primitive Data (36 個) に収まる
struct Slot {
  p: vec3f, r: f32,    // 位置, 届く半径
  color: u32,          // 光束(lm) x 色: RGB8 + 指数8
  dir: u32,            // 向き (oct16x2)。ポイントは使わない
  cone: u32,           // half: 立体角(sr), 光源の半径(m)
  id: u32,             // 下 16 bit ライト番号 / 次の 8 bit このマスからの平均の見え具合。NONE は空き
};
fn lightId(id: u32) -> u32 { return id & 0xffffu; }
fn bakedVis(id: u32) -> f32 { return f32((id >> 16u) & 255u) / 255.0; }

struct Inst { x: vec4f, y: vec4f, z: vec4f, receiver: u32, flags: u32, seed: f32, pad: f32 };

struct Occ {           // 影を落とす部品 (MDF 1 個)
  x: vec4f, y: vec4f, z: vec4f,   // ワールド -> 局所
  lo: vec4f,                       // 箱の最小, 拡大率
  size: vec4f,                     // 箱の大きさ, ボクセルの代表寸法(m)
  off: vec4f,                      // アトラスの先頭テクセル
  dim: vec4f,                      // テクセル数 - 1
};

const NONE = 0xffffffffu;
const PI = 3.14159265;
const LIST = 64u;      // 1 ライトの遮蔽物の表 (先頭が個数)
const SLOTS = 16u;     // バッファ上の枠。実際に使うのは frame.b.x 個

// 下描きの番号: マス 18 bit / 材質 4 bit / 粗さ 10 bit
fn gRid(g: u32) -> u32 { return g & 0x3ffffu; }
fn gMat(g: u32) -> u32 { return (g >> 18u) & 15u; }
fn gRough(g: u32) -> f32 { return f32(g >> 22u) / 1023.0; }
fn unpackColor(c: u32) -> vec3f {
  let v = unpack4x8unorm(c);
  return v.xyz * exp2(v.w * 255.0 - 128.0);
}
fn octDecode(e: vec2f) -> vec3f {
  var n = vec3f(e, 1.0 - abs(e.x) - abs(e.y));
  let t = max(-n.z, 0.0);
  n.x += select(t, -t, n.x >= 0.0);
  n.y += select(t, -t, n.y >= 0.0);
  return normalize(n);
}
fn hash21(p: vec2f) -> f32 {
  var q = fract(vec3f(p.xyx) * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}
fn hash31(p3: vec3f) -> f32 {
  var q = fract(p3 * 0.1031);
  q += dot(q, q.zyx + 31.32);
  return fract((q.x + q.y) * q.z);
}
fn vnoise(p: vec2f) -> f32 {
  let i = floor(p); let f = fract(p); let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash21(i), hash21(i + vec2f(1, 0)), u.x), mix(hash21(i + vec2f(0, 1)), hash21(i + vec2f(1, 1)), u.x), u.y);
}
fn worldFromDepth(px: vec2f, depth: f32, f: ptr<uniform, Frame>) -> vec3f {
  let ndc = vec2f(px.x * (*f).size.z * 2.0 - 1.0, 1.0 - px.y * (*f).size.w * 2.0);
  let h = (*f).invViewProj * vec4f(ndc, depth, 1.0);
  return h.xyz / h.w;
}

// 光度 (cd) x 距離減衰 x 円錐。立体角 omega から円錐の縁を戻す: cos = 1 - omega / 2pi
fn lightAtten(s: Slot, toL: vec3f, windowed: bool) -> f32 {
  let d2 = dot(toL, toL);
  let cone = unpack2x16float(s.cone);
  var a = 1.0 / (max(d2, 0.04) * cone.x);
  if (windowed) {
    let q = d2 / (s.r * s.r);
    let w = saturate(1.0 - q * q);
    a *= w * w;
  }
  if (cone.x < 12.0) {
    let c = dot(-normalize(toL), octDecode(unpack2x16snorm(s.dir)));
    let edge = 1.0 - cone.x / (2.0 * PI);
    let k = saturate((c - edge) / max((1.0 - edge) * 0.45, 1e-3));
    a *= k * k * (3.0 - 2.0 * k) * 1.35;
  }
  return a;
}
