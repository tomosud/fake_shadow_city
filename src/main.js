import { loadCity } from './scene.js';
import { Renderer } from './renderer.js';
import { Dynamics } from './dynamics.js';
import { viewProj, invert, add, norm, sub } from './math.js';

const $ = s => document.querySelector(s), url = new URLSearchParams(location.search);
const opt = { sdfRes: 32, lowScale: 2, view: 0, exposure: 0.9, ambient: 0.05, gain: 1, bias: 0.05, slots: 2, fill: 2, floorGrid: true, floorMix: 1, steps: 16, shadow: 1, source: 1, spec: 2, wet: 0.8, pre: true, contact: 0.35, renderScale: 1, walk: true, hand: false, cam: 1 };
const defaults = { ...opt };
for (const [k, v] of url) if (k in opt) opt[k] = typeof opt[k] === 'boolean' ? v === '1' || v === 'true' : +v;

const PANEL = [
  ['場所', 'cam', 'select', null, 'カメラを決まった位置へ移します'],
  ['影', 'shadow', 'seg', [['なし', 0], ['部品の距離場', 1], ['粗い距離場', 2]], '部品の距離場 = 部品ごとの低解像度 SDF（MDF）。粗い距離場 = 街全体で 1 枚（GDF）'],
  ['影を解く所', 'pre', 'seg', [['画面で先に', true], ['マテリアル内', false]], '先に低解像度の画面で 2 灯分だけ解いておくか、マテリアルの中でその場で解くか'],
  ['1 マスの灯数', 'slots', 'seg', [['1', 1], ['2', 2], ['4', 4], ['15（比較用）', 15]], '15 はほぼ制限なし。2 灯との差を見るためのもので、画面での先行計算は使いません'],
  ['床のライト', 'floorGrid', 'seg', [['部品ごと', false], ['4 m 格子', true]], '床は部品の大きさと関係なく、世界座標の 4 m 四方ごとに自分の灯を持ちます。立体に重なる所は高さで分けます'],
  ['マスの境目', 'floorMix', 'seg', [['そのまま', 0], ['補間', 1], ['ディザ', 2], ['両方', 3]], '補間 = 影を追わない灯と平均の光を、隣のマスと混ぜます。ディザ = 画素ごとに隣のマスの灯も確率で使います。時間方向の平均 (TAA) が無いので粒が見えます。どちらも床の 4 m 格子だけに効きます'],
  ['あふれた灯', 'fill', 'seg', [['捨てる', 0], ['影なしで足す', 2]], '3・4 灯目は影を追わず、焼いておいた「そのマスからの平均の見え具合」を掛けて足し、その先はマスごとに平均の光 1 色へまとめます。マスの継ぎ目が目立たなくなります'],
  ['照り', 'spec', 'seg', [['なし', 0], ['持っている灯だけ', 1], ['＋路面の映り込み', 2]], '路面の映り込みは、灯ごとに反射が伸びる範囲だけを帯で描きます'],
  ['見る物', 'view', 'select', [['完成', 0], ['光だけ（白い模型）', 1], ['遮蔽（赤 = 1 灯目 緑 = 2 灯目）', 2], ['ライトを持つマス', 3], ['距離場を引いた回数', 4], ['先行計算で足りず解き直した所', 5], ['粗い距離場そのもの', 6], ['ライトの位置', 7]]],
  ['路面の濡れ', 'wet', 'range', [0, 1, 0.01]], ['露出', 'exposure', 'range', [0.1, 4, 0.05]], ['環境光', 'ambient', 'range', [0, 1, 0.01], '全体照明の代わりの弱い空の光。0 で小さなライトだけになります'],
  ['光源の大きさ', 'source', 'range', [0.1, 4, 0.1], '大きいほど影の縁がやわらかくなります'],
  ['接触影の長さ m', 'contact', 'range', [0, 1, 0.05], '低解像度の距離場でつぶれる細かい影を、画面の深度で補います'],
  ['先行計算の縮小', 'lowScale', 'seg', [['等倍', 1], ['1/2', 2], ['1/3', 3], ['1/4', 4]]],
  ['距離場の細かさ', 'sdfRes', 'seg', [['8', 8], ['16', 16], ['32', 32], ['48', 48]], '部品のいちばん長い辺を何マスに切るか。変えると焼き直します'],
  ['人を歩かせる', 'walk', 'check'], ['手持ちのライト', 'hand', 'check', null, 'カメラの前に 1 灯足します（F キー）。割り当てと影はその場で更新されます'],
];

const cam = { eye: [0, 2, 0], yaw: 0, pitch: 0, fov: 65 };
let city, R, dyn, busy = false;

function goto(i) {
  const c = city.cameras[i]; if (!c) return;
  cam.eye = c.p.slice(); const f = norm(sub(c.t, c.p)); cam.yaw = Math.atan2(f[0], -f[2]); cam.pitch = Math.asin(f[1]); cam.fov = c.fov;
}

function buildPanel() {
  const root = $('#controls'), sync = [];
  const set = async (k, v) => {
    opt[k] = v;
    if (k === 'cam') goto(v);
    if (k === 'sdfRes') { busy = true; status('距離場を焼き直しています'); await R.rebake(v); status(''); busy = false; }
    sync.forEach(f => f());
  };
  for (const [label, k, kind, arg, tip] of PANEL) {
    const row = document.createElement('div'); row.className = `row ${kind}`;
    const id = `c-${k}`; row.innerHTML = `<label for="${id}" ${tip ? `title="${tip}"` : ''}>${label}</label>`;
    if (kind === 'select') {
      const s = document.createElement('select'); s.id = id;
      (arg || city.cameras.map((c, i) => [c.label, i])).forEach(([t, v]) => s.add(new Option(t, v)));
      s.onchange = () => set(k, +s.value); sync.push(() => { s.value = opt[k]; }); row.append(s);
    } else if (kind === 'seg') {
      const g = document.createElement('div'); g.className = 'segs'; g.id = id; g.setAttribute('role', 'group'); g.setAttribute('aria-label', label);
      arg.forEach(([t, v]) => { const b = document.createElement('button'); b.type = 'button'; b.textContent = t; b.onclick = () => set(k, v); sync.push(() => b.setAttribute('aria-pressed', opt[k] === v)); g.append(b); });
      row.append(g);
    } else if (kind === 'range') {
      const s = document.createElement('input'), o = document.createElement('output'); s.type = 'range'; s.id = id;[s.min, s.max, s.step] = arg;
      s.oninput = () => set(k, +s.value); sync.push(() => { s.value = opt[k]; o.textContent = (+opt[k]).toFixed(2); }); row.append(s, o);
    } else {
      const s = document.createElement('input'); s.type = 'checkbox'; s.id = id; s.onchange = () => set(k, s.checked); sync.push(() => { s.checked = opt[k]; }); row.append(s);
    }
    if (tip) { const p = document.createElement('p'); p.textContent = tip; row.append(p); }
    root.append(row);
  }
  $('#reset').onclick = () => { const N = opt.sdfRes; Object.assign(opt, defaults, { cam: opt.cam, sdfRes: N }); goto(opt.cam); sync.forEach(f => f()); };
  $('#fold').onclick = () => { const p = $('#panel').classList.toggle('closed'); $('#fold').textContent = p ? '設定を開く' : '閉じる'; $('#fold').setAttribute('aria-expanded', !p); };
  sync.forEach(f => f()); buildPanel.set = set;
}
const status = t => { $('#status').textContent = t; $('#status').hidden = !t; };

function input() {
  const keys = new Set(), cv = $('#view'); let drag = null, speed = 5;
  addEventListener('keydown', e => {
    if (e.target.matches('input[type=range],select')) return;
    keys.add(e.code); if (e.code === 'KeyF' && !e.repeat) buildPanel.set('hand', !opt.hand);
  });
  addEventListener('keyup', e => keys.delete(e.code)); addEventListener('blur', () => keys.clear());
  cv.addEventListener('pointerdown', e => { cv.setPointerCapture(e.pointerId); drag = [e.clientX, e.clientY]; cv.focus(); });
  cv.addEventListener('pointermove', e => { if (!drag) return; cam.yaw += (e.clientX - drag[0]) * 0.0035; cam.pitch = Math.max(-1.55, Math.min(1.55, cam.pitch - (e.clientY - drag[1]) * 0.0035)); drag = [e.clientX, e.clientY]; });
  for (const n of ['pointerup', 'pointercancel']) cv.addEventListener(n, () => { drag = null; });
  cv.addEventListener('wheel', e => { e.preventDefault(); cam.eye = add(cam.eye, view().f, -Math.sign(e.deltaY) * speed * 0.35); }, { passive: false });
  return dt => {
    const v = view(), s = speed * dt * (keys.has('ShiftLeft') || keys.has('ShiftRight') ? 4 : 1), k = (a, b) => (keys.has(a) ? 1 : 0) - (keys.has(b) ? 1 : 0);
    cam.eye = add(cam.eye, v.f, k('KeyW', 'KeyS') * s); cam.eye = add(cam.eye, v.r, k('KeyD', 'KeyA') * s); cam.eye[1] += k('KeyE', 'KeyQ') * s;
  };
}
const view = () => {
  const a = (R.w || 16) / (R.h || 9), fov = 2 * Math.atan(Math.tan(cam.fov * Math.PI / 360) * (a < 1.4 ? 1 : 1.4 / a) * (cam.fov > 80 ? 0.7 : 1));
  return viewProj(cam.eye, cam.yaw, cam.pitch, fov, a, 0.08);
};

let last = performance.now(), fps = 60, clock = 0, tick = 0;
function step(now, fixed) {
  const dt = fixed ?? Math.min(0.1, (now - last) / 1000); if (fixed === undefined) fps = fps * 0.95 + 0.05 / Math.max(1e-3, (now - last) / 1000); last = now;
  if (busy || R.lost) return;
  clock += dt; step.move?.(dt);
  R.resize(); const v = view();
  const t0 = performance.now();
  dyn.update(clock, opt.walk, opt.hand, add(add(cam.eye, v.f, 2.6), v.r, 0.7));
  R.frame({ eye: cam.eye, vp: v.m, ivp: invert(v.m), r: v.r, u: v.u, time: clock });
  step.cpu = (step.cpu || 0) * 0.95 + (performance.now() - t0) * 0.05;
  if (++tick % 20 === 0) report();
}
function report() {
  const m = R.timer?.ms, s = city.stats, L = city.lists; let n = 0, k = 0;
  for (let i = 0; i < city.lights.length - 1; i++) { n += L[i * 64]; k++; }
  // 右上: 処理ごとの ms。順番は描く順に固定する
  const f = v => `${v.toFixed(2)} ms`, order = ['下描き', '遮蔽の先行計算', '路面の映り込み', 'マテリアル', '仕上げ'], ms = m ? order.filter(k => k in m).map(k => [k, f(m[k])]) : [];
  $('#ms').innerHTML = [['GPU 合計', m ? f(Object.values(m).reduce((a, b) => a + b, 0)) : '計測できません', 'sum'], ...ms, ['CPU の更新', f(step.cpu || 0)]].map(([a, b, c]) => `<dt class="${c || ''}">${a}</dt><dd class="${c || ''}">${b}</dd>`).join('');
  const rows = [];
  rows.push(['画面', `${R.w}×${R.h} / ${fps.toFixed(0)} fps`], ['ライト', `${(city.lights.length - 1).toLocaleString()} 灯`], ['光の届くマス', s.lit.toLocaleString()],
    ['2 灯で足りる光の量', `${(s.kept / s.total * 100).toFixed(1)} %`], ['1 灯が調べる部品', `平均 ${(n / k).toFixed(1)} 個`], ['距離場', `${R.atlasInfo.count} 部品 ${R.atlasInfo.mb.toFixed(0)} MB`]);
  $('#stats').innerHTML = rows.map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join('');
}

async function main() {
  try {
    status('街データを読み込み'); city = await loadCity(status);
    R = await Renderer.create($('#view'), city, opt, status);
    if (url.get('size')) R.fixed = url.get('size').split('x').map(Number);
    dyn = new Dynamics(city, R);
    goto(opt.cam); buildPanel(); step.move = input(); status('');
    window.app = { opt, cam, city, R, dyn, goto, set: buildPanel.set, step: dt => step(performance.now(), dt), idle: () => R.device.queue.onSubmittedWorkDone() };
    if (url.get('noloop') !== '1') { const loop = t => { step(t); requestAnimationFrame(loop); }; requestAnimationFrame(loop); }
    window.ready = true;
  } catch (e) { console.error(e); window.failed = String(e.stack || e); status(e.message || String(e)); $('#status').classList.add('error'); }
}
main();
