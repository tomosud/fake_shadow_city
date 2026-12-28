import { SLOTS, LIST, NONE, SAMPLES } from './scene.js';

const U = () => GPUBufferUsage, T = () => GPUTextureUsage;
const load = n => fetch(`src/shaders/${n}.wgsl${window.VER || ''}`).then(r => r.text());

export class Renderer {
  static async create(canvas, city, opt, progress) {
    if (!navigator.gpu) throw new Error('このブラウザーは WebGPU に対応していません。最新の Chrome か Edge で開いてください。');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('WebGPU で使える GPU が見つかりません。ブラウザーの設定でハードウェア アクセラレーションを有効にしてください。');
    const L = adapter.limits, big = Math.min(L.maxStorageBufferBindingSize, 1 << 30);
    const features = ['timestamp-query'].filter(f => adapter.features.has(f));
    const device = await adapter.requestDevice({ requiredFeatures: features, requiredLimits: { maxStorageBufferBindingSize: big, maxBufferSize: Math.min(L.maxBufferSize, 1 << 30) } });
    const r = new Renderer();
    Object.assign(r, { canvas, city, device, adapter, opt, errors: [] });
    device.addEventListener('uncapturederror', e => { r.errors.push(e.error.message); console.error(e.error.message); });
    device.lost.then(i => { r.lost = i.message; console.error('device lost', i.message); });
    r.ctx = canvas.getContext('webgpu');
    r.format = navigator.gpu.getPreferredCanvasFormat();
    r.ctx.configure({ device, format: r.format, alphaMode: 'opaque' });
    await r.init(progress);
    return r;
  }

  buf(size, usage, data) {
    const b = this.device.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage: usage | U().COPY_DST });
    if (data) this.device.queue.writeBuffer(b, 0, data.buffer || data, data.byteOffset || 0, data.byteLength);
    return b;
  }

  async init(progress) {
    const d = this.device, c = this.city, S = U().STORAGE;
    const [common, trace, scene, vis, bake, gdf, assign, cards, post] = await Promise.all(['common', 'trace', 'scene', 'vis', 'bake', 'gdf', 'assign', 'cards', 'post'].map(load));
    this.src = { common, trace, scene, vis, bake, gdf, assign, cards, post };
    this.linear = d.createSampler({ magFilter: 'linear', minFilter: 'linear' });

    this.frameBuf = this.buf(512, U().UNIFORM);
    this.vbuf = this.buf(c.vertexData.byteLength, U().VERTEX | S, c.vertexData);
    this.ibuf = this.buf(c.indexData.byteLength, U().INDEX | S, c.indexData);
    this.instData = new ArrayBuffer(c.instances.length * 64);
    this.order = [];                         // 描画順 (部品ごとにまとめる) -> 配置番号
    this.draws = [];
    const by = c.meshes.map(() => []);
    c.instances.forEach(o => by[o.m].push(o));
    by.forEach((a, m) => { if (a.length) { this.draws.push([c.meshes[m].count, a.length, c.meshes[m].first, 0, this.order.length]); a.forEach(o => { o.draw = this.order.length; this.order.push(o.i); }); } });
    c.instances.forEach(o => this.packInst(o));
    this.instBuf = this.buf(this.instData.byteLength, S, this.instData);
    this.slotGpu = this.buf(c.slotBuf.byteLength, S | U().COPY_SRC);
    this.lightGpu = this.buf(c.lightBuf.byteLength, S, c.lightBuf);
    this.floorGpu = this.buf(c.floor.table.byteLength, S, c.floor.table);
    this.listGpu = this.buf(c.lists.byteLength, S);

    progress('低解像度の距離場を焼く'); await tick();
    await this.bakeSdf(this.opt.sdfRes);
    progress('粗い距離場 (GDF) を作る'); await tick();
    this.setupGdfBounds();
    await this.bakeGdf();
    const H = c.height;
    this.hmap = d.createTexture({ size: [H.n, H.n], format: 'r32float', usage: T().TEXTURE_BINDING | T().COPY_DST });
    d.queue.writeTexture({ texture: this.hmap }, H.data, { bytesPerRow: H.n * 4 }, [H.n, H.n]);
    progress('シェーダーを準備'); await tick();
    await this.pipelines();
    this.timer = this.device.features.has('timestamp-query') ? new Timer(d) : null;
    progress('遮蔽物の表とライトの割り当て'); await tick();
    c.buildLists(); c.buildLightGrid(); c.assignAll();
    this.statsBefore = c.stats;
    this.uploadAll();
    await this.refineAssign();
    this.uploadAll();
  }

  uploadAll() {
    const q = this.device.queue, c = this.city;
    q.writeBuffer(this.slotGpu, 0, c.slotBuf); q.writeBuffer(this.listGpu, 0, c.lists); q.writeBuffer(this.lightGpu, 0, c.lightBuf);
  }

  packInst(o) {
    const at = o.draw * 16, f = new Float32Array(this.instData), u = new Uint32Array(this.instData), m = this.city.meshes[o.m];
    f.set(o.x, at); u[at + 12] = o.rb; u[at + 13] = m.f; f[at + 14] = (Math.sin(o.i * 12.9898) * 43758.5453 % 1 + 1) % 1;
  }
  packOcc(o) {
    const m = this.city.meshes[o.m], b = m.brick, at = o.i * 28, F = this.occData, x = o.x, s2 = o.scale * o.scale;
    if (!b) return;
    for (let e = 0; e < 3; e++) {   // 逆変換 (回転 + 均一拡大)
      F[at + e * 4] = x[e] / s2; F[at + e * 4 + 1] = x[4 + e] / s2; F[at + e * 4 + 2] = x[8 + e] / s2;
      F[at + e * 4 + 3] = -(x[e] * x[3] + x[4 + e] * x[7] + x[8 + e] * x[11]) / s2;
    }
    F.set([...b.lo, o.scale], at + 12); F.set([...b.size, b.voxel * o.scale], at + 16);
    F.set([...b.off, 0], at + 20); F.set([b.dim[0] - 1, b.dim[1] - 1, b.dim[2] - 1, 0], at + 24);
  }

  // ---- MDF のアトラス
  async bakeSdf(N) {
    const d = this.device, c = this.city, t0 = performance.now();
    const list = c.meshes.filter(m => m.sdf);
    for (const m of list) {
      const ext = [0, 1, 2].map(i => Math.max(m.hi[i] - m.lo[i], 0.01)), mx = Math.max(...ext), n = mx > 12 ? N * 2 : N, vox = Math.max(mx / n, 0.04);
      const inner = ext.map(e => Math.max(5, Math.min(n, Math.ceil(e / vox))));
      const cell = ext.map((e, i) => e / inner[i]);
      const dim = inner.map(v => v + 3); dim[0] += dim[0] & 1;      // 両側に 1 セルずつ余白。x は偶数
      const step = cell.map((s, i) => (ext[i] + 2 * s) / (dim[i] - 1));
      const lo = m.lo.map((v, i) => v - cell[i]);
      m.brick = { dim, lo, step, size: step.map((s, i) => s * (dim[i] - 1)), voxel: Math.min(vox, Math.max(...cell)) };
    }
    // 棚づめ
    const W = 512, H = 512; let x = 0, y = 0, z = 0, row = 0, lay = 0;
    list.sort((a, b) => b.brick.dim[2] - a.brick.dim[2] || b.brick.dim[1] - a.brick.dim[1]);
    for (const m of list) {
      const [a, b, e] = m.brick.dim;
      if (x + a > W) { x = 0; y += row; row = 0; }
      if (y + b > H) { x = 0; y = 0; row = 0; z += lay; lay = 0; }
      m.brick.off = [x, y, z]; x += a; row = Math.max(row, b); lay = Math.max(lay, e);
    }
    const D = z + lay, bytes = W * H * D * 2;
    this.atlasInfo = { W, H, D, mb: bytes / 1048576, count: list.length, res: N, texels: list.reduce((s, m) => s + m.brick.dim[0] * m.brick.dim[1] * m.brick.dim[2], 0) };
    const out = this.buf(bytes, U().STORAGE | U().COPY_SRC);
    const jobs = new ArrayBuffer(list.length * 256);
    list.forEach((m, i) => {
      const u = new Uint32Array(jobs, i * 256, 20), f = new Float32Array(jobs, i * 256, 20), b = m.brick;
      u.set([m.first, m.count, W, H, ...b.off, 0, ...b.dim, 0]); f.set([...b.lo, 0, ...b.step, 0], 12);
    });
    const jb = this.buf(jobs.byteLength, U().UNIFORM, jobs);
    const mod = d.createShaderModule({ code: this.src.bake });
    const layout = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: 4, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 80 } },
      { binding: 1, visibility: 4, buffer: { type: 'read-only-storage' } }, { binding: 2, visibility: 4, buffer: { type: 'read-only-storage' } }, { binding: 3, visibility: 4, buffer: { type: 'storage' } }] });
    const pipe = await d.createComputePipelineAsync({ layout: d.createPipelineLayout({ bindGroupLayouts: [layout] }), compute: { module: mod, entryPoint: 'main' } });
    const bg = d.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: jb, size: 80 } }, { binding: 1, resource: { buffer: this.vbuf } }, { binding: 2, resource: { buffer: this.ibuf } }, { binding: 3, resource: { buffer: out } }] });
    // 1 回の投入が重くなりすぎないように分ける
    let enc = d.createCommandEncoder(), pass = enc.beginComputePass(), work = 0;
    pass.setPipeline(pipe);
    for (let i = 0; i < list.length; i++) {
      const b = list[i].brick.dim;
      pass.setBindGroup(0, bg, [i * 256]); pass.dispatchWorkgroups(Math.ceil(b[0] / 8), Math.ceil(b[1] / 4), Math.ceil(b[2] / 4));
      work += b[0] * b[1] * b[2] * list[i].count / 3;
      if (work > 6e8) { pass.end(); d.queue.submit([enc.finish()]); await d.queue.onSubmittedWorkDone(); enc = d.createCommandEncoder(); pass = enc.beginComputePass(); pass.setPipeline(pipe); work = 0; }
    }
    pass.end();
    this.atlas?.destroy();
    this.atlas = d.createTexture({ size: [W, H, D], dimension: '3d', format: 'r16float', usage: T().TEXTURE_BINDING | T().COPY_DST });
    enc.copyBufferToTexture({ buffer: out, bytesPerRow: W * 2, rowsPerImage: H }, { texture: this.atlas }, [W, H, D]);
    d.queue.submit([enc.finish()]); await d.queue.onSubmittedWorkDone();
    out.destroy(); jb.destroy();
    this.occData = new Float32Array(c.instances.length * 28);
    c.instances.forEach(o => this.packOcc(o));
    this.occGpu ||= this.buf(this.occData.byteLength, U().STORAGE);
    d.queue.writeBuffer(this.occGpu, 0, this.occData);
    this.atlasInfo.ms = performance.now() - t0;
  }

  setupGdfBounds() {
    const P = this.city.lights.filter(l => l.r).map(l => l.p), lo = [0, 1, 2].map(i => Math.min(...P.map(p => p[i])) - 8), hi = [0, 1, 2].map(i => Math.max(...P.map(p => p[i])) + 8);
    const vox = Math.max(0.5, (hi[0] - lo[0]) / 768, (hi[2] - lo[2]) / 768);
    const dim = lo.map((v, i) => Math.ceil((hi[i] - v) / vox)); dim[0] = Math.ceil(dim[0] / 128) * 128;
    this.gdfInfo = { lo, dim, vox, cap: 5, mb: dim[0] * dim[1] * dim[2] * 2 / 1048576 };
  }
  async bakeGdf() {
    const d = this.device, c = this.city, g = this.gdfInfo, n = g.dim[0] * g.dim[1] * g.dim[2], t0 = performance.now();
    const acc = this.buf(n * 4, U().STORAGE), packed = this.buf(n * 2, U().STORAGE | U().COPY_SRC);
    const list = c.instances.filter(o => c.meshes[o.m].sdf && !c.isMover(o)), jobs = new ArrayBuffer((list.length + 1) * 256), used = [];
    list.forEach((o, i) => {
      const b = c.instBox(o), a = [0, 1, 2].map(k => Math.max(0, Math.floor((b[k] - g.cap - g.lo[k]) / g.vox))), e = [0, 1, 2].map(k => Math.min(g.dim[k], Math.ceil((b[k + 3] + g.cap - g.lo[k]) / g.vox)));
      const s = a.map((v, k) => e[k] - v); if (Math.min(...s) <= 0) return;
      const u = new Uint32Array(jobs, i * 256, 16), f = new Float32Array(jobs, i * 256, 16);
      u.set([...a, 0, ...s, g.cap * 1000, ...g.dim, o.i]); f.set([...g.lo, g.vox], 12); used.push([i, s]);
    });
    { const u = new Uint32Array(jobs, list.length * 256, 16), f = new Float32Array(jobs, list.length * 256, 16); u.set([0, 0, 0, 0, 0, 0, 0, g.cap * 1000, ...g.dim, 0]); f.set([...g.lo, g.vox], 12); }
    const jb = this.buf(jobs.byteLength, U().UNIFORM, jobs), mod = d.createShaderModule({ code: this.src.common.replace(/fn worldFromDepth[\s\S]*?\n}\n/, '') + this.src.gdf });
    const layout = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: 4, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 64 } }, { binding: 1, visibility: 4, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: 4, texture: { viewDimension: '3d' } }, { binding: 3, visibility: 4, sampler: {} }, { binding: 4, visibility: 4, buffer: { type: 'storage' } }, { binding: 5, visibility: 4, buffer: { type: 'storage' } }] });
    const pl = d.createPipelineLayout({ bindGroupLayouts: [layout] });
    const [clear, splat, pack] = await Promise.all(['clear', 'splat', 'pack'].map(entryPoint => d.createComputePipelineAsync({ layout: pl, compute: { module: mod, entryPoint } })));
    const bg = d.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: jb, size: 64 } }, { binding: 1, resource: { buffer: this.occGpu } }, { binding: 2, resource: this.atlas.createView() }, { binding: 3, resource: this.linear }, { binding: 4, resource: { buffer: acc } }, { binding: 5, resource: { buffer: packed } }] });
    const flat = (p, count) => { const w = Math.ceil(count / 64); p.dispatchWorkgroups(Math.min(w, 65535), Math.ceil(w / 65535)); };
    const enc = d.createCommandEncoder(), p = enc.beginComputePass(), tail = [list.length * 256];
    p.setPipeline(clear); p.setBindGroup(0, bg, tail); flat(p, n);
    p.setPipeline(splat); for (const [i, s] of used) { p.setBindGroup(0, bg, [i * 256]); p.dispatchWorkgroups(...s.map(v => Math.ceil(v / 4))); }
    p.setPipeline(pack); p.setBindGroup(0, bg, tail); flat(p, n / 2);
    p.end();
    this.gdf?.destroy();
    this.gdf = d.createTexture({ size: g.dim, dimension: '3d', format: 'r16float', usage: T().TEXTURE_BINDING | T().COPY_DST });
    enc.copyBufferToTexture({ buffer: packed, bytesPerRow: g.dim[0] * 2, rowsPerImage: g.dim[1] }, { texture: this.gdf }, g.dim);
    d.queue.submit([enc.finish()]); await d.queue.onSubmittedWorkDone();
    acc.destroy(); packed.destroy(); jb.destroy(); g.ms = performance.now() - t0;
  }

  async pipelines() {
    const d = this.device, s = this.src, VFC = 7, FC = 6;
    const ro = (binding, visibility) => ({ binding, visibility, buffer: { type: 'read-only-storage' } });
    this.L0 = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: VFC, buffer: {} }, ro(1, VFC), ro(2, 2)] });
    this.L1 = d.createBindGroupLayout({ entries: [ro(0, FC), ro(1, FC), ro(2, FC), ro(3, VFC), { binding: 4, visibility: FC, texture: { viewDimension: '3d' } }, { binding: 5, visibility: VFC, texture: { viewDimension: '3d' } }, { binding: 6, visibility: VFC, sampler: {} }] });
    const scr = [{ binding: 0, visibility: FC, texture: { sampleType: 'depth' } }, { binding: 1, visibility: FC, texture: { sampleType: 'uint' } }, { binding: 2, visibility: FC, texture: {} }];
    this.L2 = d.createBindGroupLayout({ entries: scr });
    this.L2v = d.createBindGroupLayout({ entries: [...scr, { binding: 3, visibility: FC, texture: {} }, { binding: 4, visibility: FC, texture: {} }] });
    this.L3v = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: 4, storageTexture: { access: 'write-only', format: 'rgba8unorm' } }] });
    this.L3h = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: 1, texture: { sampleType: 'unfilterable-float' } }] });
    this.L3a = d.createBindGroupLayout({ entries: [ro(0, 4), { binding: 1, visibility: 4, buffer: { type: 'storage' } }, ro(2, 4)] });
    this.LP = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: 2, texture: {} }, { binding: 1, visibility: 2, sampler: {} }, { binding: 2, visibility: 2, texture: {} }, { binding: 3, visibility: 2, texture: { sampleType: 'depth' } }, { binding: 4, visibility: 2, buffer: {} }, { binding: 5, visibility: 2, texture: { viewDimension: '3d' } }] });
    const pl = (...g) => d.createPipelineLayout({ bindGroupLayouts: g });
    const mod = async (label, ...c) => { const m = d.createShaderModule({ label, code: c.join('\n') }); const i = await m.getCompilationInfo(); for (const e of i.messages) if (e.type === 'error') { const t = `${label}:${e.lineNum}: ${e.message}`; this.errors.push(t); console.error(t); } return m; };
    const rough = s.scene.match(/fn ggxSphere[\s\S]*?(?=fn litWindow)/)[0];
    const mScene = await mod('scene', s.common, s.trace, s.scene);
    const mVis = await mod('vis', s.common, s.trace, s.vis);
    const mCards = await mod('cards', s.common, s.trace, rough, s.cards);
    const mAssign = await mod('assign', s.common, s.trace, s.assign);
    const mPost = await mod('post', s.common, s.post);
    const buffers = [{ arrayStride: 24, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'sint8x4' }, { shaderLocation: 2, offset: 16, format: 'unorm8x4' }, { shaderLocation: 3, offset: 20, format: 'uint32' }] }];
    const vertex = { module: mScene, entryPoint: 'vs', buffers }, primitive = { topology: 'triangle-list', cullMode: 'none' };
    const add = { color: { srcFactor: 'one', dstFactor: 'one' }, alpha: { srcFactor: 'one', dstFactor: 'one' } };
    const layoutMain = pl(this.L0, this.L1, this.L2v);
    const post = (entryPoint, format) => d.createRenderPipelineAsync({ layout: pl(this.LP), vertex: { module: mPost, entryPoint: 'vs' }, fragment: { module: mPost, entryPoint, targets: [{ format }] } });
    const depth = (depthCompare, depthWriteEnabled = false) => ({ format: 'depth32float', depthCompare, depthWriteEnabled });
    [this.pPre, this.pMain, this.pVis, this.pCards, this.pBulb, this.pDown, this.pUp, this.pFinal, this.pFxaa, this.pAssign] = await Promise.all([
      d.createRenderPipelineAsync({ layout: pl(this.L0), vertex, primitive, fragment: { module: mScene, entryPoint: 'fsPre', targets: [{ format: 'r32uint' }, { format: 'rgb10a2unorm' }] }, depthStencil: depth('greater', true) }),
      d.createRenderPipelineAsync({ layout: layoutMain, vertex, primitive, fragment: { module: mScene, entryPoint: 'fsMain', targets: [{ format: 'rgba16float' }] }, depthStencil: depth('equal') }),
      d.createComputePipelineAsync({ layout: pl(this.L0, this.L1, this.L2, this.L3v), compute: { module: mVis, entryPoint: 'main' } }),
      d.createRenderPipelineAsync({ layout: pl(this.L0, this.L1, this.L2, this.L3h), vertex: { module: mCards, entryPoint: 'vs' }, primitive: { topology: 'triangle-strip' }, fragment: { module: mCards, entryPoint: 'fs', targets: [{ format: 'rgba16float', blend: add }] } }),
      d.createRenderPipelineAsync({ layout: pl(this.L0, this.L1), vertex: { module: mCards, entryPoint: 'vsBulb' }, primitive: { topology: 'triangle-strip' }, fragment: { module: mCards, entryPoint: 'fsBulb', targets: [{ format: 'rgba16float', blend: add }] }, depthStencil: depth('greater') }),
      post('down', 'rgba16float'), post('up', 'rgba16float'), post('final_', 'rgba8unorm'), post('fxaa', this.format),
      d.createComputePipelineAsync({ layout: pl(this.L0, this.L1, this.L2, this.L3a), compute: { module: mAssign, entryPoint: 'main' } }),
    ]);
    this.g0 = d.createBindGroup({ layout: this.L0, entries: [{ binding: 0, resource: { buffer: this.frameBuf } }, { binding: 1, resource: { buffer: this.instBuf } }, { binding: 2, resource: { buffer: this.floorGpu } }] });
    this.g3h = d.createBindGroup({ layout: this.L3h, entries: [{ binding: 0, resource: this.hmap.createView() }] });
    this.makeTraceGroup();
    // 街の描画は束にまとめて使い回す
    const bundle = (colorFormats, pipe, groups) => {
      const e = d.createRenderBundleEncoder({ colorFormats, depthStencilFormat: 'depth32float', depthReadOnly: pipe === this.pMain });
      e.setPipeline(pipe); e.setVertexBuffer(0, this.vbuf); e.setIndexBuffer(this.ibuf, 'uint32'); groups.forEach((g, i) => e.setBindGroup(i, g));
      for (const a of this.draws) e.drawIndexed(...a);
      return e.finish();
    };
    this.makeBundles = () => { this.bPre = bundle(['r32uint', 'rgb10a2unorm'], this.pPre, [this.g0]); this.bMain = bundle(['rgba16float'], this.pMain, [this.g0, this.g1, this.g2v]); };
  }
  makeTraceGroup() {
    this.g1 = this.device.createBindGroup({ layout: this.L1, entries: [this.slotGpu, this.occGpu, this.listGpu, this.lightGpu].map((buffer, binding) => ({ binding, resource: { buffer } })).concat([{ binding: 4, resource: this.atlas.createView() }, { binding: 5, resource: this.gdf.createView() }, { binding: 6, resource: this.linear }]) });
  }

  async rebake(N) {
    this.opt.sdfRes = N;
    await this.bakeSdf(N); await this.bakeGdf(); this.makeTraceGroup();
    await this.refineAssign(); this.uploadAll();
    this.w = 0;   // 距離場を見ている束をすべて作り直す
  }

  // 見え具合を GPU で調べて、壁の向こうの灯に枠を取られないようにする
  async refineAssign() {
    const d = this.device, c = this.city, n = c.receiverCount * SLOTS;
    const F = new Float32Array(128); this.frameValues(F, null); d.queue.writeBuffer(this.frameBuf, 0, F);
    const B = new Float32Array(n * 8);
    for (let i = 0; i < n; i++) { const u = c.slotU[i * 8 + 7]; if (u === NONE) continue; const b = c.bestOf(u & 0xffff, Math.floor(i / SLOTS)); if (b) B.set(b, i * 8); }
    const bb = this.buf(B.byteLength, U().STORAGE, B), sb = this.buf(c.samples.byteLength, U().STORAGE, c.samples), out = this.buf(n * 8, U().STORAGE | U().COPY_SRC), rb = d.createBuffer({ size: n * 8, usage: U().COPY_DST | U().MAP_READ });
    const tex = (format) => d.createTexture({ size: [1, 1], format, usage: T().TEXTURE_BINDING | T().RENDER_ATTACHMENT }).createView();
    const g2 = d.createBindGroup({ layout: this.L2, entries: ['depth32float', 'r32uint', 'rgb10a2unorm'].map((f, binding) => ({ binding, resource: tex(f) })) });
    const g3 = d.createBindGroup({ layout: this.L3a, entries: [{ binding: 0, resource: { buffer: sb } }, { binding: 1, resource: { buffer: out } }, { binding: 2, resource: { buffer: bb } }] });
    const e = d.createCommandEncoder(), p = e.beginComputePass();
    p.setPipeline(this.pAssign);[this.g0, this.g1, g2, g3].forEach((g, i) => p.setBindGroup(i, g)); p.dispatchWorkgroups(Math.ceil(n / 64)); p.end();
    e.copyBufferToBuffer(out, 0, rb, 0, n * 8); d.queue.submit([e.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    c.applySeen(new Float32Array(rb.getMappedRange())); rb.unmap();
    [sb, bb, out, rb].forEach(b => b.destroy());
  }

  frameValues(F, cam) {
    const o = this.opt, g = this.gdfInfo, h = this.city.height;
    if (cam) { F.set(cam.vp, 0); F.set(cam.ivp, 16); F.set([...cam.eye, cam.time], 32); }
    const w = this.w || 1, hh = this.h || 1;
    F.set([w, hh, 1 / w, 1 / hh], 36); F.set([this.lw || 1, this.lh || 1, o.lowScale, o.view], 40);
    F.set([o.exposure, o.ambient, o.gain * 0.12, o.bias], 44);
    F.set([o.slots, o.steps, cam ? o.shadow : 1, o.source], 48);
    const c = [o.spec, o.wet, o.pre ? 1 : 0, o.contact];
    const right = cam ? [...cam.r, 0] : [0, 0, 0, 0], up = cam ? [...cam.u, 0] : [0, 0, 0, 0];
    F.set(c, 52); F.set(right, 56); F.set(up, 60);
    F.set([...g.lo, g.vox], 64); F.set([...g.dim, g.cap], 68); F.set([h.x0, h.z0, 1 / h.w, 1 / h.d], 72); F.set([o.fill, o.floorGrid ? 1 : 0, o.floorMix & 1, o.floorMix >> 1], 76); { const f = this.city.floor; F.set([f.x0, f.z0, f.nx, f.nz], 80); }
  }

  resize() {
    const s = this.opt.renderScale, dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = this.fixed ? this.fixed[0] : Math.max(64, Math.round(this.canvas.clientWidth * dpr * s)), h = this.fixed ? this.fixed[1] : Math.max(64, Math.round(this.canvas.clientHeight * dpr * s));
    if (w === this.w && h === this.h && this.ls === this.opt.lowScale) return;
    const d = this.device; this.w = w; this.h = h; this.ls = this.opt.lowScale; this.lw = Math.ceil(w / this.ls); this.lh = Math.ceil(h / this.ls);
    this.canvas.width = w; this.canvas.height = h;
    this.tex?.forEach(t => t.destroy()); this.tex = [];
    const mk = (format, usage, size = [w, h]) => { const t = d.createTexture({ size, format, usage }); this.tex.push(t); return t.createView(); };
    const RT = T().RENDER_ATTACHMENT | T().TEXTURE_BINDING;
    this.vDepth = mk('depth32float', RT); this.vId = mk('r32uint', RT); this.vNrm = mk('rgb10a2unorm', RT);
    this.vVis = mk('rgba8unorm', T().STORAGE_BINDING | T().TEXTURE_BINDING, [this.lw, this.lh]);
    this.vGloss = mk('rgba16float', RT, [this.lw, this.lh]);
    this.vHdr = mk('rgba16float', RT); this.vLdr = mk('rgba8unorm', RT);
    this.mips = []; for (let i = 1; i <= 6; i++) this.mips.push(mk('rgba16float', RT, [Math.max(1, w >> i), Math.max(1, h >> i)]));
    this.ups = this.mips.slice(0, 5).map((_, i) => mk('rgba16float', RT, [Math.max(1, w >> (i + 1)), Math.max(1, h >> (i + 1))]));
    const scr = [this.vDepth, this.vId, this.vNrm].map((resource, binding) => ({ binding, resource }));
    this.g2 = d.createBindGroup({ layout: this.L2, entries: scr }); this.g2v = d.createBindGroup({ layout: this.L2v, entries: [...scr, { binding: 3, resource: this.vVis }, { binding: 4, resource: this.vGloss }] });
    this.g3v = d.createBindGroup({ layout: this.L3v, entries: [{ binding: 0, resource: this.vVis }] });
    const P = (a, b) => d.createBindGroup({ layout: this.LP, entries: [a, this.linear, b, this.vDepth, { buffer: this.frameBuf }, this.gdf.createView()].map((resource, binding) => ({ binding, resource })) });
    const any = this.mips[5];
    this.gDown = this.mips.map((_, i) => P(i ? this.mips[i - 1] : this.vHdr, i === 5 ? this.vLdr : any));
    this.gUp = this.ups.map((_, i) => P(i === 4 ? this.mips[5] : this.ups[i + 1], this.vLdr));
    this.gFinal = P(this.vHdr, this.ups[0]); this.gFxaa = P(this.vLdr, any);
    this.makeBundles();
  }

  frame(cam) {
    this.resize();
    const d = this.device, F = new Float32Array(128), o = this.opt;
    this.frameValues(F, cam); d.queue.writeBuffer(this.frameBuf, 0, F);
    const enc = d.createCommandEncoder(), tm = this.timer; tm?.begin();
    const ts = name => tm ? { timestampWrites: tm.slot(name) } : {};
    let p = enc.beginRenderPass({ colorAttachments: [{ view: this.vId, loadOp: 'clear', storeOp: 'store' }, { view: this.vNrm, loadOp: 'clear', storeOp: 'store' }], depthStencilAttachment: { view: this.vDepth, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' }, ...ts('下描き') });
    p.executeBundles([this.bPre]); p.end();
    if (o.pre && o.slots <= 4) {
      p = enc.beginComputePass(ts('遮蔽の先行計算')); p.setPipeline(this.pVis);[this.g0, this.g1, this.g2, this.g3v].forEach((g, i) => p.setBindGroup(i, g)); p.dispatchWorkgroups(Math.ceil(this.lw / 8), Math.ceil(this.lh / 8)); p.end();
    }
    if (o.spec === 2 && o.wet > 0 && o.view === 0) {
      p = enc.beginRenderPass({ colorAttachments: [{ view: this.vGloss, loadOp: 'clear', storeOp: 'store' }], ...ts('路面の映り込み') }); p.setPipeline(this.pCards);[this.g0, this.g1, this.g2, this.g3h].forEach((g, i) => p.setBindGroup(i, g)); p.draw(22, this.city.lights.length); p.end();
    } else { p = enc.beginRenderPass({ colorAttachments: [{ view: this.vGloss, loadOp: 'clear', storeOp: 'store' }] }); p.end(); }
    const hdr = { view: this.vHdr, loadOp: 'load', storeOp: 'store' }, dro = { view: this.vDepth, depthReadOnly: true };
    p = enc.beginRenderPass({ colorAttachments: [{ ...hdr, loadOp: 'clear' }], depthStencilAttachment: dro, ...ts('マテリアル') }); p.executeBundles([this.bMain]); p.end();
    const n = this.city.lights.length, final = o.view === 0 || o.view === 1 || o.view === 7;
    // 仕上げ = 灯の玉の始まりから FXAA の終わりまで
    const w = tm?.slot('仕上げ'), from = w ? { timestampWrites: { querySet: w.querySet, beginningOfPassWriteIndex: w.beginningOfPassWriteIndex } } : {}, to = w ? { timestampWrites: { querySet: w.querySet, endOfPassWriteIndex: w.endOfPassWriteIndex } } : {}, bulbs = final && o.view !== 1;
    if (bulbs) { p = enc.beginRenderPass({ colorAttachments: [hdr], depthStencilAttachment: dro, ...from }); p.setPipeline(this.pBulb); p.setBindGroup(0, this.g0); p.setBindGroup(1, this.g1); p.draw(4, n); p.end(); }
    const full = (view, pipe, g, t = {}) => { const q = enc.beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store' }], ...t }); q.setPipeline(pipe); q.setBindGroup(0, g); q.draw(3); q.end(); };
    this.mips.forEach((v, i) => full(v, this.pDown, this.gDown[i], i === 0 && !bulbs ? from : {}));
    for (let i = 4; i >= 0; i--) full(this.ups[i], this.pUp, this.gUp[i]);
    full(this.vLdr, this.pFinal, this.gFinal);
    full(this.ctx.getCurrentTexture().createView(), this.pFxaa, this.gFxaa, to);
    tm?.resolve(enc); d.queue.submit([enc.finish()]); tm?.read();
  }
}

const tick = () => new Promise(r => setTimeout(r));

class Timer {
  constructor(d) {
    this.d = d; this.set = d.createQuerySet({ type: 'timestamp', count: 32 });
    this.res = d.createBuffer({ size: 256, usage: U().QUERY_RESOLVE | U().COPY_SRC });
    this.free = [0, 1, 2].map(() => d.createBuffer({ size: 256, usage: U().COPY_DST | U().MAP_READ })); this.ms = {}; this.raw = {}; this.count = 0;
  }
  begin() { this.names = []; this.buf = this.free.pop(); }
  slot(name) { const i = this.names.length * 2; this.names.push(name); return { querySet: this.set, beginningOfPassWriteIndex: i, endOfPassWriteIndex: i + 1 }; }
  resolve(e) { if (!this.buf) return; e.resolveQuerySet(this.set, 0, this.names.length * 2, this.res, 0); e.copyBufferToBuffer(this.res, 0, this.buf, 0, 256); }
  read() {
    const b = this.buf, names = this.names; if (!b) return;
    b.mapAsync(GPUMapMode.READ).then(() => {
      const t = new BigUint64Array(b.getMappedRange()); this.count++;
      for (const k of Object.keys(this.ms)) if (!names.includes(k)) { delete this.ms[k]; delete this.raw[k]; }
      names.forEach((k, i) => { const v = Number(t[i * 2 + 1] - t[i * 2]) / 1e6; if (v >= 0 && v < 1000) { this.raw[k] = v; this.ms[k] = this.ms[k] === undefined ? v : this.ms[k] * 0.9 + v * 0.1; } });
      b.unmap(); this.free.push(b);
    }).catch(() => {});
  }
}
