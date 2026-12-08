#!/usr/bin/env python3
"""Approximate grasp-quality metrics for Fast-Grasp'D outputs (replication helper).

The repository ships no evaluation code, so this re-implements the geometric
metrics of the paper's Table II (contact threshold 5 mm) as closely as the paper
text allows:

  CA   contact area [cm^2]: object surface area within `thresh` of the hand
       (or inside it), estimated from area-weighted surface samples.
  IV   intersection volume [cm^3]: volume inside both the object and the hand.
       Hand links are approximated by their convex hulls (the Allegro STL
       links are box-like but not all watertight).
  eps  Ferrari-Canny epsilon (L1 grasp wrench space) of the contact points
       (<= thresh), friction cone mu=0.5 with 8 edges, torques scaled by the
       object's max radius.
  Vol  volume of that 6-D grasp wrench space hull.
  SD   (simulated displacement) is NOT computed: it needs the authors' physics
       evaluation, which is not released.

Usage: python eval_grasps.py <grasp_outputs/allegro_ycb> [--thresh 0.005] [--topk 10]
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

import warp as wp
import warp.sim

wp.config.quiet = True
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
URDF = os.path.join(REPO, "assets/grippers/allegro_right_simplified/allegro_right_display.urdf")


def build_hand():
    b = wp.sim.ModelBuilder()
    wp.sim.parse_urdf(
        URDF, b,
        xform=wp.transform(np.zeros(3), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -math.pi * 0.5)),
        floating=True, density=0.1, armature=0.1, stiffness=0.0, damping=0.0,
    )
    model = b.finalize("cpu")
    # collect unique (body, mesh) shapes; URDF lists every mesh as visual + collision
    shapes, seen = [], set()
    for i in range(b.shape_count):
        g = b.shape_geo_src[i]
        if not isinstance(g, wp.sim.Mesh):
            continue
        key = (b.shape_body[i], len(g.vertices), round(float(np.sum(g.vertices)), 6))
        if key in seen:
            continue
        seen.add(key)
        v = np.asarray(g.vertices) * np.asarray(b.shape_geo_scale[i])
        shapes.append((b.shape_body[i], np.array(b.shape_transform[i]), v, np.asarray(g.indices).reshape(-1, 3)))
    return model, shapes


def tf_to_mat(t):
    t = np.asarray(t, dtype=np.float64)
    m = np.eye(4)
    m[:3, :3] = trimesh.transformations.quaternion_matrix([t[6], t[3], t[4], t[5]])[:3, :3]
    m[:3, 3] = t[:3]
    return m


def posed_hand(model, shapes, q):
    model.joint_q.assign(np.asarray(q, dtype=np.float32))
    state = model.state()
    wp.sim.eval_fk(model, model.joint_q, model.joint_qd, None, state)
    body_q = state.body_q.numpy()
    links = []
    for body, xf, v, f in shapes:
        M = tf_to_mat(body_q[body]) @ tf_to_mat(xf)
        links.append(trimesh.Trimesh(v, f, process=False).apply_transform(M))
    return links


def wrench_metrics(pts, normals, com, rmax, mu=0.5, edges=8):
    if len(pts) < 2:
        return 0.0, 0.0
    W = []
    for p, n in zip(pts, normals):
        n = -n / np.linalg.norm(n)  # force pushes into the object
        a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        t1 = np.cross(n, a); t1 /= np.linalg.norm(t1)
        t2 = np.cross(n, t1)
        for k in range(edges):
            th = 2 * np.pi * k / edges
            f = n + mu * (math.cos(th) * t1 + math.sin(th) * t2)
            f /= np.linalg.norm(f)
            W.append(np.concatenate([f, np.cross(p - com, f) / rmax]))
    W = np.asarray(W)
    try:
        hull = ConvexHull(W, qhull_options="QJ")
    except Exception:
        return 0.0, 0.0
    off = hull.equations[:, -1]  # n.x + off <= 0 inside; distance of origin = -off
    eps = float(np.min(-off)) if np.all(off < 0) else 0.0
    return max(eps, 0.0), float(hull.volume)


def evaluate(obj_path, npys, model, shapes, thresh, rng):
    obj = trimesh.load(obj_path, force="mesh")
    com = obj.vertices.mean(axis=0)
    rmax = np.linalg.norm(obj.vertices - com, axis=1).max()
    surf, fidx = trimesh.sample.sample_surface(obj, 20000, seed=0)
    snorm = obj.face_normals[fidx]
    # interior grid of the object for IV (2 mm voxels)
    h = 0.002
    lo, hi = obj.bounds
    g = np.stack(np.meshgrid(*[np.arange(lo[i] + h / 2, hi[i], h) for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
    inside_obj = g[obj.contains(g)]
    res = []
    for f in npys:
        q = np.load(f)
        links = posed_hand(model, shapes, q)
        hand = trimesh.util.concatenate(links)
        _, dist, _ = trimesh.proximity.closest_point(hand, surf)
        hulls = [l.convex_hull for l in links]
        in_hand = np.zeros(len(surf), bool)
        in_vol = np.zeros(len(inside_obj), bool)
        for hl in hulls:
            bb_lo, bb_hi = hl.bounds
            m = np.all((surf > bb_lo) & (surf < bb_hi), 1)
            if m.any():
                in_hand[np.where(m)[0][hl.contains(surf[m])]] = True
            m = np.all((inside_obj > bb_lo) & (inside_obj < bb_hi), 1)
            if m.any():
                in_vol[np.where(m)[0][hl.contains(inside_obj[m])]] = True
        contact = (dist < thresh) | in_hand
        ca = obj.area * contact.mean() * 1e4  # cm^2
        iv = in_vol.sum() * h ** 3 * 1e6  # cm^3
        ci = np.where(contact)[0]
        if len(ci) > 150:
            ci = rng.choice(ci, 150, replace=False)
        eps, vol = wrench_metrics(surf[ci], snorm[ci], com, rmax)
        # how many distinct fingers / palm touch (links within thresh)
        n_links = sum(1 for l in links if np.min(trimesh.proximity.closest_point(obj, l.vertices)[1]) < thresh
                      or obj.contains(l.vertices).any())
        res.append(dict(file=os.path.basename(f), CA=ca, IV=iv, eps=eps, Vol=vol, links_in_contact=n_links))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--thresh", type=float, default=0.005)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    model, shapes = build_hand()
    allres = {}
    for d in sorted(glob.glob(os.path.join(a.root, "*"))):
        npys = sorted(glob.glob(os.path.join(d, "*.npy")))
        if not npys:
            continue
        name = os.path.basename(d)
        obj_set = os.path.basename(a.root).split("_", 1)[1]
        r = evaluate(os.path.join(REPO, "assets", obj_set, name + ".obj"), npys, model, shapes, a.thresh, rng)
        allres[name] = r
        k = sorted(r, key=lambda x: -x["eps"])[: a.topk]
        def m(rs, key):
            return float(np.mean([x[key] for x in rs]))
        print(f"[eval] {name:24s} n={len(r):3d} | all: CA {m(r,'CA'):6.2f} IV {m(r,'IV'):5.2f} eps {m(r,'eps'):.3f} "
              f"Vol {m(r,'Vol'):.2f} FC {np.mean([x['eps']>0 for x in r])*100:5.1f}% links {m(r,'links_in_contact'):.1f}"
              f" | top{len(k)}: CA {m(k,'CA'):6.2f} IV {m(k,'IV'):5.2f} eps {m(k,'eps'):.3f} Vol {m(k,'Vol'):.2f}")
    flat = [x for r in allres.values() for x in r]
    tops = [x for r in allres.values() for x in sorted(r, key=lambda x: -x["eps"])[: a.topk]]
    if not flat:
        print("[eval] no grasps found"); sys.exit(1)
    summ = {}
    for lab, rs in (("all", flat), (f"top{a.topk}", tops)):
        summ[lab] = {k: float(np.mean([x[k] for x in rs])) for k in ("CA", "IV", "eps", "Vol", "links_in_contact")}
        summ[lab]["force_closure_frac"] = float(np.mean([x["eps"] > 0 for x in rs]))
        summ[lab]["n"] = len(rs)
        s = summ[lab]
        print(f"[eval] MEAN {lab:6s} n={s['n']:3d}: CA {s['CA']:.2f} cm2  IV {s['IV']:.2f} cm3  eps {s['eps']:.3f}  "
              f"Vol {s['Vol']:.2f}  force-closure {s['force_closure_frac']*100:.1f}%  links-in-contact {s['links_in_contact']:.1f}")
    print("[eval] paper Table II (YCB, Allegro, Ours, top10): CA 49.17 cm2  IV 5.62 cm3  eps 0.18  Vol 3.42  SD 1.66 cm")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(per_object=allres, summary=summ), fh, indent=1)


if __name__ == "__main__":
    main()
