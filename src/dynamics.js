// 動く物: 歩く人 (受け手であり遮蔽物でもある) と、手持ちのライト
import { SLOTS, LIST } from './scene.js';

export class Dynamics {
  constructor(city, renderer) {
    this.c = city; this.r = renderer; this.dirty = new Set(); this.last = null; this.placed = false;
    this.walkers = city.instances.filter(o => city.isMover(o)).map((o, i) => {
      const x0 = o.x.slice(), s = o.scale, f = [x0[2] / s, x0[10] / s], y0 = x0[7];   // 局所 +Z が前
      const base = city.heightAt(x0[3], x0[11]);
      const reach = sgn => { let k = 0; for (; k < 5; k += 0.5) if (Math.abs(city.heightAt(x0[3] + f[0] * sgn * (k + 0.5), x0[11] + f[1] * sgn * (k + 0.5)) - base) > 0.35) break; return k; };
      return { o, x0, f, y0, base, a: reach(1), b: reach(-1), phase: i * 1.7 };
    });
  }
  writeSlots(r, n = 1) { this.r.device.queue.writeBuffer(this.r.slotGpu, r * SLOTS * 32, this.c.slotBuf, r * SLOTS * 32, n * SLOTS * 32); }

  update(t, walk, hand, handPos) {
    const { c, r } = this, q = r.device.queue, extra = new Map();
    if (hand) this.moveHand(handPos); else if (this.last) this.moveHand(null);
    for (const w of this.walkers) {
      const o = w.o, L = w.a + w.b, x = o.x;
      if (walk && L > 0.6) {
        const T = L / 1.2, u = ((t + w.phase) % (2 * T)) / T, back = u > 1, s = back ? w.a - (u - 1) * L : u * L - w.b;
        const px = w.x0[3] + w.f[0] * s, pz = w.x0[11] + w.f[1] * s, k = back ? -1 : 1;
        x.splice(0, 12, w.x0[0] * k, w.x0[1], w.x0[2] * k, px, w.x0[4] * k, w.x0[5], w.x0[6] * k, w.y0 + c.heightAt(px, pz) - w.base + Math.abs(Math.sin((t + w.phase) * 5.5)) * 0.03, w.x0[8] * k, w.x0[9], w.x0[10] * k, pz);
      }
      if (walk || !w.done) {
        r.packInst(o); r.packOcc(o);
        q.writeBuffer(r.instBuf, o.draw * 64, r.instData, o.draw * 64, 64);
        q.writeBuffer(r.occGpu, o.i * 112, r.occData, o.i * 28, 28);
        c.updateReceivers(o);
        c.assign(o.rb); this.writeSlots(o.rb); w.done = !walk;
      }
      // この人に当たるライトの遮蔽物の表に、この人を足す
      const g = c.lightGrid.get((Math.floor(x[3] / 8) + 4096) * 8192 + Math.floor(x[11] / 8) + 4096);
      if (g) for (const i of g) if (c.touches(c.lights[i], o)) { const a = extra.get(i) || []; if (a.length < 4) a.push(o.i); extra.set(i, a); }
    }
    for (const i of new Set([...this.dirty, ...extra.keys()])) {
      c.writeList(i, extra.get(i) || []);
      q.writeBuffer(r.listGpu, i * LIST * 4, c.lists, i * LIST, LIST);
    }
    this.dirty = new Set(extra.keys());
  }

  moveHand(p) {
    const { c, r } = this, i = c.handLight, l = c.lights[i];
    if (p && this.last && Math.hypot(p[0] - l.p[0], p[1] - l.p[1], p[2] - l.p[2]) < 0.02) return;
    const touched = new Set(l.r ? c.receiversNear(l.p, l.r) : []);
    if (l.r) c.gridLight(i, false);
    if (p) { l.p = p.slice(); l.r = 9; c.gridLight(i, true); c.receiversNear(p, l.r).forEach(k => touched.add(k)); } else l.r = 0;
    this.last = p ? p.slice() : null;
    c.staticLists[i] = c.gather(l); this.dirty.add(i);
    c.writeLight(i); r.device.queue.writeBuffer(r.lightGpu, i * 32, c.lightBuf, i * 32, 32);
    for (const k of touched) { c.assign(k); this.writeSlots(k); }
  }
}
