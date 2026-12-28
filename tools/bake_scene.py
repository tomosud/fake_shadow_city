"""Graybox プロジェクト -> Web アプリ用の街データ (assets/city.bin + city.json)。

  python tools/bake_scene.py <プロジェクトの写し> [--cache x.pkl]   (環境変数 GRAYBOX_TOOL に graybox の道具の場所)

原本ではなく写しを渡すこと (開くだけでキャッシュが書かれることがある)。

やること
  1. 部品ごとのメッシュ (共有) と配置を書き出す
  2. 広い部品 (道路・歩道・大壁) を CELL m のマスに切る。マス = ライトを 2 灯まで持つ単位 (受け手)
  3. 部品の種類ごとの「灯具の位置」からライトを作る。部品が置かれた数だけライトが増える
"""
import argparse
import gzip
import json
import math
import os
import pickle
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

CELL_GROUND = 4.0
CELL_WALL = 5.0
BIG = 8.5

# 材質の番号 (頂点カラーの A に入る)。シェーダーの MAT_* と同じ
MAT = dict(plain=0, glass=1, emissive=2, asphalt=3, paving=4, metal=5, foliage=6, paint=7, marking=8, sign=9)
GLASS = {(0.07, 0.13, 0.17), (0.08, 0.21, 0.35), (0.03, 0.05, 0.07)}
LAMP_COLORS = {(0.9, 0.8, 0.55), (0.85, 0.87, 0.85)}


def load(folder, cache):
    if cache and Path(cache).exists():
        return pickle.load(open(cache, 'rb'))
    root = Path(os.environ['GRAYBOX_TOOL'])   # graybox の道具 (primitive_scene) の場所
    sys.path.insert(0, str(root))
    from primitive_scene.export_geometry import loader
    from primitive_scene.geometry import compile_scene
    from primitive_scene.project import Project
    p = Project(folder)
    s = p.scene()
    c = compile_scene(s, loader(p, s))
    if cache:
        pickle.dump((s, c), open(cache, 'wb'))
    return s, c


def material(asset_id, asset, part, trim, col):
    c = tuple(round(float(x), 2) for x in col[:3])
    role, tags = asset.get('role'), asset.get('tags', [])
    base = part.rstrip('0123456789').rstrip('_')
    if base in ('lantern', 'bulb', 'light', 'light_field', 'downlight', 'downlights', 'glow', 'lens', 'green', 'red',
                'lamp_f', 'lamp_r', 'dest', 'name_en', 'name_jr', 'atre', 'letters') and role != 'person':
        return MAT['emissive']
    if asset_id == 'board_light' and base == 'body':
        return MAT['emissive']
    if role == 'sign' and base in ('box', 'face', 'cells') and 'signage' in tags:
        return MAT['sign']
    if asset_id.startswith('mark_'):
        return MAT['marking']
    if c in GLASS:
        return MAT['glass']
    if role in ('road',):
        return MAT['asphalt']
    if role in ('sidewalk', 'floor', 'ground', 'ramp', 'stair'):
        return MAT['paving']
    if role in ('plant', 'tree'):
        return MAT['foliage'] if c[1] > c[0] and c[1] > c[2] else MAT['plain']
    if role == 'vehicle':
        return MAT['paint']
    if trim == 'metal' or role in ('fence', 'lamp', 'machine', 'barrier'):
        return MAT['metal']
    return MAT['plain']


def clip(poly, axis, value, keep_less):
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        da, db = a[axis] - value, b[axis] - value
        if not keep_less:
            da, db = -da, -db
        if da <= 0:
            out.append(a)
        if (da < 0 < db) or (db < 0 < da):
            t = da / (da - db)
            out.append(a + (b - a) * t)
    return out


def near_lights(tris, uses, LP, LR):
    """どれかのライトの届く範囲に掛かる三角形だけ True (箱と球の判定)。"""
    lo, hi = tris.min(1), tris.max(1)
    hit = np.zeros(len(tris), bool)
    for q in uses:
        M = np.array(q['matrix'], float).reshape(4, 4).T
        s = np.linalg.norm(M[:3, 0])
        L = (LP - M[:3, 3]) @ M[:3, :3] / (s * s)
        R = LR / s
        sel = np.all((L + R[:, None] > lo.min(0)) & (L - R[:, None] < hi.max(0)), axis=1)
        for c, r in zip(L[sel], R[sel]):
            d = np.maximum(np.maximum(lo - c, c - hi), 0)
            hit |= (d * d).sum(1) < r * r
    return hit


def split_cells(tris, near, cell, origin, axes):
    """三角形を軸ごとのマスで切り、(三角形, 属性の番号, マス) を返す。ライトの届かない三角形は切らない。"""
    out = []
    for ti, tri in enumerate(tris):
        if near is not None and not near[ti]:
            out.append((tuple(tri), ti, ()))
            continue
        polys = [(list(tri), ())]
        for ax in axes:
            nxt = []
            for poly, key in polys:
                lo = min(p[ax] for p in poly)
                hi = max(p[ax] for p in poly)
                i0 = math.floor((lo - origin[ax]) / cell + 1e-6)
                i1 = math.floor((hi - origin[ax]) / cell - 1e-6)
                if i1 <= i0:
                    nxt.append((poly, key + (i0,)))
                    continue
                for i in range(i0, i1 + 1):
                    q = clip(poly, ax, origin[ax] + i * cell, False) if i > i0 else poly
                    q = clip(q, ax, origin[ax] + (i + 1) * cell, True) if i < i1 else q
                    if len(q) >= 3:
                        nxt.append((q, key + (i,)))
            polys = nxt
        for poly, key in polys:
            for k in range(1, len(poly) - 1):
                t = (poly[0], poly[k], poly[k + 1])
                if np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) > 1e-7:
                    out.append((t, ti, key))
    return out


CAMERAS = [('a2_forecourt', '駅前'), ('a3_bus_street', 'バス通りの歩道'), ('a4_north_corner', '交差点の角'), ('a5_hq_front', '前庭'),
           ('a6_hq_door', '大庇の下'), ('a7_lobby', 'ロビー'), ('a8_store', '店の前'), ('a9_stair_down', '裏階段'),
           ('b1_corner', '坂の上'), ('b2_slope', '坂の途中'), ('b3_rear', '裏口'), ('o3_bus_street', '通りを見下ろす'), ('o1_overview', '上空')]

# ---------------------------------------------------------------- lights

WARM = (1.0, 0.72, 0.42)
BULB = (1.0, 0.60, 0.28)
WHITE = (1.0, 0.93, 0.84)
COOL = (0.78, 0.90, 1.0)
SODIUM = (1.0, 0.52, 0.18)
RED = (1.0, 0.08, 0.05)
GREEN = (0.15, 1.0, 0.45)
SIGN_COLORS = dict(blue=(0.25, 0.5, 1.0), red=(1.0, 0.16, 0.10), white=(1.0, 0.96, 0.9), orange=(1.0, 0.5, 0.12),
                   yellow=(1.0, 0.78, 0.2), green=(0.25, 1.0, 0.4), pink=(1.0, 0.35, 0.6), cream=(1.0, 0.85, 0.6),
                   black=(1.0, 0.9, 0.75), brown=(1.0, 0.65, 0.35), navy=(0.3, 0.45, 1.0), offwhite=(1.0, 0.95, 0.88))


def pt(p, color, lm, r, src=0.08, kind='point'):
    return dict(p=p, d=None, omega=4 * math.pi, c=color, lm=lm, r=r, s=src, k=kind)


def spot(p, d, omega, color, lm, r, src=0.06, kind='spot'):
    return dict(p=p, d=d, omega=omega, c=color, lm=lm, r=r, s=src, k=kind)


def sockets(aid, asset, lo, hi, rnd, ctx):
    """部品の局所座標で灯具を返す。rnd は配置ごとの乱数。"""
    tags = set(asset.get('tags', []))
    role = asset.get('role')
    W, H = hi[0], hi[1]
    L = []
    if aid.startswith('lamp_lantern'):
        L.append(pt((0.6, 4.12, 0), BULB, 2600, 9.0, 0.16, 'street'))
        if aid.endswith('2'):
            L.append(pt((-0.6, 4.12, 0), BULB, 2600, 9.0, 0.16, 'street'))
    elif aid.startswith('lamp_road'):
        L.append(spot((hi[0] - 0.35, hi[1] - 0.2, 0), (0, -1, 0), 2.6, SODIUM if ctx['i'] % 3 else WHITE, 9000, 15, 0.15, 'street'))
    elif aid == 'hq_store_pendant':
        L.append(spot((0, -1.55, 0), (0, -1, 0), 3.2, BULB, 800, 5.0, 0.08, 'interior'))
    elif aid == 'board_light':
        L.append(pt((0, 0.85, 0.3), WHITE, 260, 2.6, 0.2, 'sign'))
    elif aid == 'vending':
        L.append(pt((0, 1.3, 0.65), COOL, 700, 4.0, 0.25, 'sign'))
    elif aid == 'phone_booth':
        L.append(spot((0, 2.1, 0), (0, -1, 0), 3.6, COOL, 700, 4.0, 0.08, 'sign'))
    elif aid == 'map_board':
        L.append(spot((0, 2.35, 0.5), (0, -0.85, -0.5), 1.4, WHITE, 350, 3.2, 0.05, 'sign'))
    elif aid == 'bus_stop_pole':
        L.append(pt((0, 1.45, 0.3), WHITE, 220, 2.6, 0.12, 'sign'))
    elif aid == 'bus_shelter_400':
        for x in (1.0, 3.0):
            L.append(spot((x, 2.5, 0.7), (0, -1, 0), 2.6, COOL, 700, 5.0, 0.12, 'canopy'))
    elif aid.startswith('sign_proj'):
        c = SIGN_COLORS.get(aid.rsplit('_', 1)[1], WHITE)
        for sx in (-1, 1):
            L.append(pt((sx * 0.55, H * 0.30, 0.6), c, 620, 4.6, 0.30, 'sign'))
    elif aid.startswith('sign_panel'):
        c = SIGN_COLORS.get(aid.split('_')[2], WHITE)
        n = max(1, round(W / 4.5))
        for i in range(n):
            L.append(pt((W * (i + 0.5) / n, -0.10, hi[2] + 0.55), c, 420 + 60 * min(H, 3), 4.6, 0.30, 'sign'))
    elif aid.startswith('sign_roof'):
        c = SIGN_COLORS.get(aid.split('_')[2], WHITE)
        for x in (-W * 0.5, W * 0.5):
            L.append(pt((x, 1.0, 1.2), c, 1800, 8.0, 0.35, 'sign'))
    elif aid in ('kume_sign', 'kantei_sign', 'atre_signs', 'st21_band'):
        n = max(1, round(W / 5))
        for i in range(n):
            L.append(pt((W * (i + 0.5) / n, H * 0.3, hi[2] + 0.5), WHITE, 500, 4.5, 0.25, 'sign'))
    elif aid == 'hq_canopy':
        for x in (4.8, 7.0, 9.2, 11.4, 13.6):
            L.append(spot((x, 4.18, 2.6), (0, -1, 0), 1.7, WHITE, 1300, 7.5, 0.08, 'canopy'))
        for x in (6.0, 10.5):
            L.append(spot((x, 4.18, 7.5), (0, -1, 0), 1.7, WHITE, 1300, 7.5, 0.08, 'canopy'))
    elif aid == 'hq_lobby_ceiling':
        for i in range(6):
            L.append(spot((4.7, 3.95, -2.6 - 4.5 * i), (0, -1, 0), 4.2, WARM, 2100, 7.0, 0.30, 'interior'))
    elif aid == 'westexit_canopy':
        for i in range(6):
            L.append(spot((2.0 + 3.8 * i, 3.48, 1.6), (0, -1, 0), 2.6, WHITE, 1300, 6.5, 0.10, 'canopy'))
        for x in (4.6, 11.1, 17.9):
            L.append(pt((x, 5.0, 0.7), WHITE, 500, 4.0, 0.25, 'sign'))
    elif aid == 'westexit_hall':
        for x in (3.0, 9.0):
            for z in (-3.0, -8.0):
                L.append(spot((x, 3.6, z), (0, -1, 0), 3.6, COOL, 1700, 6.5, 0.2, 'interior'))
    elif aid == 'jrtokyu_canopy':
        for i in range(5):
            L.append(spot((3 + 6.0 * i, 4.8, 2.3), (0, -1, 0), 2.4, WHITE, 1500, 7.5, 0.10, 'canopy'))
    elif aid == 'hq_store_shell':
        for x in (29, 34, 39, 44):
            L.append(spot((x, 4.3, -5.0), (0, -1, 0), 3.6, WARM, 1700, 7.0, 0.15, 'interior'))
    elif aid.startswith('picasso_awning'):
        n = 3
        for i in range(n):
            L.append(spot((W * (i + 0.5) / n, -0.05, 0.7), (0, -1, 0.15), 2.2, WHITE, 1000, 6.0, 0.08, 'shop'))
    elif aid.startswith('awning'):
        L.append(spot((W / 2, 0.0, 0.7), (0, -1, 0.1), 2.2, WARM, 900, 5.5, 0.08, 'shop'))
    elif aid == 'hq_rear_ground':
        for x in (2.5, 7.5):
            L.append(spot((x, 0.9, 1.0), (0, -1, 0), 2.4, WARM, 900, 6.0, 0.08, 'canopy'))
    elif aid == 'hq_entry_front':
        L.append(pt((4.7, 3.6, 0.9), WARM, 700, 5.0, 0.2, 'shop'))
    elif aid == 'mhotel_porch':
        for x in (3.0, 6.5, 10.0):
            L.append(spot((x, 4.4, 1.0), (0, -1, 0.05), 1.8, WARM, 1100, 6.5, 0.08, 'canopy'))
    elif aid == 'ivy_drum':
        for i in range(6):
            a = math.tau * i / 6
            L.append(spot((4.6 * math.cos(a), 0.3, 4.6 * math.sin(a)), (-0.12 * math.cos(a), 1, -0.12 * math.sin(a)), 1.0, WARM, 900, 9.0, 0.06, 'uplight'))
    elif aid == 'signal_arm':
        x, c = [(3.52, GREEN), (4.32, RED)][ctx['i'] % 2]
        L.append(pt((x, 5.49, 0.45), c, 260, 5.5, 0.14, 'signal'))
    elif aid == 'signal_ped':
        y, c = [(2.51, GREEN), (2.83, RED)][ctx['i'] % 2]
        L.append(pt((0, y, 0.5), c, 130, 3.4, 0.12, 'signal'))
    elif role == 'vehicle' and aid.startswith(('car', 'truck', 'bus')):
        if rnd.random() < 0.72:
            L.append(spot((hi[0] + 0.12, 0.72, 0), (1, -0.10, 0), 0.75, COOL if rnd.random() < 0.6 else WHITE, 800, 12.0, 0.25, 'car'))
            L.append(pt((lo[0] - 0.25, 0.9, 0), RED, 110, 2.8, 0.35, 'car'))
        if aid == 'bus_city':
            L.append(pt((0, 2.0, 1.7), COOL, 700, 4.5, 0.6, 'car'))
    elif role == 'tree':
        if rnd.random() < 0.65:
            a = rnd.random() * math.tau
            x, z = 0.75 * math.cos(a), 0.75 * math.sin(a)
            L.append(spot((x, 0.12, z), (-0.22 * math.cos(a), 1, -0.22 * math.sin(a)), 1.3, WARM if rnd.random() < 0.7 else COOL, 700, 7.5, 0.05, 'uplight'))
    elif aid.startswith(('hedge', 'shrub', 'planter', 'hq_planter')):
        if rnd.random() < 0.40:
            L.append(pt((hi[0] * 0.5, 0.35, hi[2] + 0.35), WARM, 150, 2.8, 0.06, 'foot'))
    elif aid.startswith('fence_park') or aid.startswith('fence_median'):
        if ctx['i'] % 3 == 0:   # 柵の足元灯
            L.append(spot((W / 2, 0.72, 0.1), (0, -1, 0.35), 2.6, WARM if ctx['i'] % 2 else COOL, 160, 3.2, 0.05, 'foot'))
    elif aid.startswith('fence_net'):
        if ctx['i'] % 4 == 0:
            L.append(spot((W / 2, 1.95, 0.15), (0, -1, 0.2), 2.4, SODIUM, 420, 5.0, 0.06, 'wall'))
    elif aid.startswith('bollard') or aid == 'hq_rear_post':
        L.append(pt((0, hi[1] + 0.12, 0), WARM, 180, 3.0, 0.06, 'foot'))
    elif aid == 'hq_pylon':
        L.append(spot((0, 0.1, 0.9), (0, 1, -0.28), 1.0, WHITE, 500, 5.0, 0.05, 'uplight'))
    elif tags & {'shop', 'entry', 'entrance', 'shopfront'}:
        tone = ctx['tone']
        if 'entry' in tags or 'entrance' in tags:
            L.append(spot((W / 2, min(H - 0.5, 3.1), 0.45), (0, -1, 0.12), 2.0, WARM, 800, 5.5, 0.07, 'shop'))
        else:
            L.append(pt((W / 2, min(H * 0.55, 2.3), 0.75), tone, 850, 5.2, 0.25, 'shop'))
    elif 'balcony' in tags:
        if rnd.random() < 0.45:
            z = hi[2] * 0.6 if hi[2] > 0.5 else 0.4
            L.append(pt((W / 2, H - 0.45, z), WARM if rnd.random() < 0.8 else COOL, 330, 3.8, 0.10, 'balcony'))
    elif 'blank' in tags or 'bay' in tags:
        if ctx['ground'] and W > 2.0 and rnd.random() < 0.8:
            L.append(spot((W / 2, min(H - 0.6, 3.0), 0.28), (0, -1, 0.18), 2.2, WARM if rnd.random() < 0.6 else WHITE, 650, 5.2, 0.06, 'wall'))
        elif not ctx['ground'] and W > 2.0 and rnd.random() < 0.13:
            L.append(pt((W / 2, 1.2, 0.55), WARM if rnd.random() < 0.6 else COOL, 330, 3.6, 0.2, 'wall'))
    elif 'mid' in tags:
        # 中景: 外周の足元に壁付けの灯
        for sx, sz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            span = (hi[2] - lo[2]) if sx else (hi[0] - lo[0])
            n = max(1, int(span / 9))
            for i in range(n):
                if rnd.random() < 0.8:
                    t = (i + 0.5) / n
                    x = (hi[0] + 0.35 if sx > 0 else lo[0] - 0.35) if sx else lo[0] + (hi[0] - lo[0]) * t
                    z = (hi[2] + 0.35 if sz > 0 else lo[2] - 0.35) if sz else lo[2] + (hi[2] - lo[2]) * t
                    L.append(spot((x, 3.2, z), (sx * 0.25, -1, sz * 0.25), 2.4, [WARM, WHITE, SODIUM, COOL][rnd.randrange(4)], 1100, 7.0, 0.08, 'mid'))
                for fl in range(1, int(H / 3.4)):   # 上の階の小さな灯
                    if rnd.random() < 0.06:
                        t = (i + rnd.random()) / n
                        x = (hi[0] + 0.45 if sx > 0 else lo[0] - 0.45) if sx else lo[0] + (hi[0] - lo[0]) * t
                        z = (hi[2] + 0.45 if sz > 0 else lo[2] - 0.45) if sz else lo[2] + (hi[2] - lo[2]) * t
                        L.append(pt((x, fl * 3.4 + 1.2, z), WARM if rnd.random() < 0.7 else COOL, 330, 3.6, 0.12, 'mid'))
    return L


def place_lights(aid, asset, lo, hi, mi, uses, inst_out, lights):
    for k, q in enumerate(uses):
        M = np.array(q['matrix'], float).reshape(4, 4).T
        nid = q['nodeId']
        inst = len(inst_out)
        inst_out.append(dict(m=mi, x=[round(float(v), 5) for v in M[:3].reshape(-1)]))
        rnd = random.Random(nid)
        building = nid.split('_f')[0]
        tone = [WARM, WHITE, COOL, WHITE, (1.0, 0.82, 0.6)][random.Random(building).randrange(5)]
        is_ground = any(s in nid for s in ('_f01_', '_f1_', '_f00_'))
        s = float(np.linalg.norm(M[:3, 0]))
        for l in sockets(aid, asset, lo, hi, rnd, dict(i=k, tone=tone, ground=is_ground)):
            p = M[:3, :3] @ np.array(l['p'], float) + M[:3, 3]
            d = [0, 0, 0]
            if l['d']:
                d = M[:3, :3] @ np.array(l['d'], float)
                d = d / np.linalg.norm(d)
            lights.append(dict(o=inst, p=[round(float(x), 3) for x in p], d=[round(float(x), 4) for x in d],
                               w=round(l['omega'], 3), c=l['c'], lm=l['lm'], r=round(l['r'] * max(s, 0.8), 2), s=l['s'], k=l['k']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('project')
    ap.add_argument('--cache')
    ap.add_argument('--out', default=str(Path(__file__).resolve().parent.parent / 'assets'))
    a = ap.parse_args()
    scene, comp = load(a.project, a.cache)
    assets, meshes, placements = scene['assets'], comp['assetMeshes'], comp['placements']
    use = defaultdict(list)
    for q in placements:
        use[q['assetId']].append(q)

    verts, idx, mesh_out, inst_out, lights = [], [], [], [], []
    nvert = 0
    order = [aid for aid in sorted(use) if len(meshes[aid]['triangles'])]
    inst_first = {}
    for mi, aid in enumerate(order):
        asset = assets[aid]
        P = np.array(meshes[aid]['positions'], float)
        inst_first[aid] = len(inst_out)
        place_lights(aid, asset, P.min(0), P.max(0), mi, use[aid], inst_out, lights)
    LP = np.array([l['p'] for l in lights], float)
    LR = np.array([l['r'] for l in lights], float)
    for aid in order:
        m, asset = meshes[aid], assets[aid]
        P = np.array(m['positions'], float)
        T = np.array(m['triangles'], int)
        N = np.array(m['cornerNormals'], float).reshape(-1, 3, 3)
        C = np.array(m['cornerColors'], float).reshape(len(T), 3, -1)[:, :, :3]
        mats = np.zeros(len(T), int)
        for r in m['partRanges']:
            trim = asset.get('parts', {}).get(r['partId'], {}).get('trim')
            for f in range(r['faceStart'], r['faceStart'] + r['faceCount']):
                mats[f] = material(aid, asset, r['partId'], trim, C[f, 0])
        lo, hi = P.min(0), P.max(0)
        role, tags = asset.get('role'), asset.get('tags', [])
        ground = role in ('road', 'sidewalk') or aid.startswith(('mark_', 'road_', 'pave_'))
        ext = hi - lo
        far = aid.startswith('vista') or aid in ('ground_far', 'rail_bed', 'rail_tracks')
        tri = P[T]
        if ground or aid == 'ground_far':
            M = np.array(use[aid][0]['matrix'], float).reshape(4, 4).T  # 地面はワールドのマス目にそろえる
            org = -M[:3, 3]
            pieces = split_cells(tri, near_lights(tri, use[aid], LP, LR), CELL_GROUND if ground else 48.0, org, (0, 2))
        elif role == 'tree':     # 枝葉は大きく、灯の範囲をいくつもまたぐ
            pieces = split_cells(tri, near_lights(tri, use[aid][:40], LP, LR), 2.6, (lo + hi) / 2 - 1.3, (0, 1, 2))
        elif not far and ext.max() > BIG and len(use[aid]) <= 4:
            pieces = split_cells(tri, near_lights(tri, use[aid], LP, LR), CELL_WALL, lo, tuple(i for i in range(3) if ext[i] > BIG * 0.7))
        else:
            pieces = [(t, i, ()) for i, t in enumerate(tri)]
        cells = {}
        seen = {}
        first = len(idx)
        for t, ti, key in pieces:
            ci = cells.setdefault(key, len(cells))
            # 切った後の法線は元の三角形の重心座標で補う (平面なら同じ値)
            A, B, D = tri[ti]
            flat = np.allclose(N[ti][0], N[ti][1], atol=1e-3) and np.allclose(N[ti][0], N[ti][2], atol=1e-3)
            for v in t:
                if flat:
                    n = N[ti][0]
                else:
                    v0, v1, v2 = B - A, D - A, v - A
                    d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
                    den = d00 * d11 - d01 * d01 or 1e-12
                    b = (d11 * d20 - d01 * d21) / den
                    c = (d00 * d21 - d01 * d20) / den
                    n = N[ti][0] * (1 - b - c) + N[ti][1] * b + N[ti][2] * c
                    n = n / (np.linalg.norm(n) or 1)
                col = C[ti][0]
                k = (round(v[0], 4), round(v[1], 4), round(v[2], 4), *np.round(n, 2), *np.round(col, 3), mats[ti], ci)
                j = seen.get(k)
                if j is None:
                    j = seen[k] = nvert
                    nvert += 1
                    verts.append((v, n, col, mats[ti], ci))
                idx.append(j)
        # SDF を持つか: 地面と標示、遠景は影を落とさない
        sdf = not (ground or far or aid == 'ground_far')
        tagset = set(tags)
        flags = (1 if tagset & {'shop', 'shopfront'} else 0) | (2 if 'bay' in tagset else 0) | \
                (4 if role in ('vehicle', 'person', 'machine', 'canopy') else 0) | (8 if aid.startswith('person_walk') else 0)
        # 公開データに固有名を残さない: 名前の代わりに役割と旗だけ
        mesh_out.append(dict(f=flags, first=first, count=len(idx) - first, cells=len(cells), lo=[round(float(x), 4) for x in lo],
                             hi=[round(float(x), 4) for x in hi], sdf=sdf, role=role, ground=bool(ground), far=bool(far),
                             tris=len(T)))

    # 24 byte 頂点: pos f32x3 / nrm snorm8x3 + 材質 u8 / 色 unorm8x4(sRGB) / マス u32
    V = np.zeros(nvert, dtype=[('p', '<f4', 3), ('n', 'i1', 3), ('m', 'u1'), ('c', 'u1', 4), ('cell', '<u4')])
    V['p'] = [v[0] for v in verts]
    V['n'] = np.clip(np.round(np.array([v[1] for v in verts]) * 127), -127, 127)
    V['m'] = [v[3] for v in verts]
    lin = np.clip(np.array([v[2] for v in verts]), 0, 1)
    V['c'][:, :3] = np.round(np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055) * 255)
    V['c'][:, 3] = 255
    V['cell'] = [v[4] for v in verts]
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    with open(out / 'city.bin.gz', 'wb') as f:
        f.write(gzip.compress(V.tobytes() + np.array(idx, '<u4').tobytes(), 9, mtime=0))
    cams = []
    for key, label in CAMERAS:
        v = scene['cameras'][key]['camera']
        cams.append(dict(label=label, p=v['position'], t=v['target'], fov=v['fov']))
    json.dump(dict(vertexCount=nvert, indexCount=len(idx), meshes=mesh_out, instances=inst_out, lights=lights, cameras=cams),
              open(out / 'city.json', 'w', encoding='utf8'), ensure_ascii=False, separators=(',', ':'))
    kinds = defaultdict(int)
    for l in lights:
        kinds[l['k']] += 1
    cells = sum(mesh_out[i['m']]['cells'] for i in inst_out)
    print(f'meshes {len(mesh_out)}  instances {len(inst_out)}  receivers {cells}  verts {nvert}  tris {len(idx) // 3}  lights {len(lights)}', dict(kinds))


if __name__ == '__main__':
    main()
