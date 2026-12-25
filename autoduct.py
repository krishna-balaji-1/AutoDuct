# -*- coding: utf-8 -*-
"""
AutoDuct - constraint-driven automated design of cooling ducts
ME2091M  |  Foundations of CAD Graphics and Geometry

Pipeline:  inlet/outlet sections + keep-out volumes
           -> B-spline centre-line, auto-repaired for clearance and bend radius
           -> rotation-minimising sweep + loft between the two sections
           -> hollow (wall-thickness) watertight triangle mesh, chord/angle-tolerance tessellation
           -> STL (ASCII + binary) / OBJ export, verification report, section raster previews

Only NumPy + Matplotlib are used.  Every geometric algorithm is written from scratch,
in the "derive - implement - visualise - verify" spirit of the course.

Layout of this file
  LEVEL 1  course functions   : view mapping, DDA, Bresenham, midpoint circle/ellipse,
                                polygon area/orientation, point-in-polygon, winding number,
                                contour arrangement, scan-line fill, Bezier, B-spline,
                                STL write (ASCII/binary) and read
  LEVEL 2  advanced functions : B-spline derivatives and curvature, rotation-minimising
                                frames with twist correction, section matching for loft,
                                chord/angle-tolerance tessellation, hollow sweep+loft mesh,
                                mesh validation (watertight, Euler number, signed volume)
  LEVEL 3  automation         : constraint-driven routing (clearance + minimum bend radius +
                                diffuser angle), parametric regeneration, reports, GUI, CLI

Run:   python autoduct.py                      (GUI)
       python autoduct.py --selftest           (verification suite)
       python autoduct.py --scenario battery_cooling --out results
       python autoduct.py --config my_duct.json --out results
Build: pyinstaller --onefile --windowed --name AutoDuct autoduct.py
"""
import os
import sys
import json
import math
import copy
import struct
import argparse
import time
import queue
import threading
from collections import Counter

import numpy as np


# =====================================================================================
#  LEVEL 1  -  COURSE FUNCTIONS
# =====================================================================================

def _rnd(x):
    """Round half up (the lecture's 'round'), returns int."""
    return int(math.floor(x + 0.5))


# ---- Lecture 01: model -> screen mapping (affine, homogeneous) ----------------------
def view_matrix(window, screen):
    """3x3 matrix M: model (mm, y up) -> device (pixels, v down).
    window = (xmin, xmax, ymin, ymax), screen = (W, H)."""
    xmin, xmax, ymin, ymax = window
    W, H = screen
    sx = (W - 1) / (xmax - xmin)
    sy = (H - 1) / (ymax - ymin)
    return np.array([[sx, 0.0, -sx * xmin],
                     [0.0, -sy, sy * ymax],
                     [0.0, 0.0, 1.0]])


def model_to_screen(points, window, screen):
    """Return (continuous device points, integer pixel points). Rounding is separate."""
    P = np.atleast_2d(np.asarray(points, float))
    M = view_matrix(window, screen)
    Q = (M @ np.c_[P, np.ones(len(P))].T).T
    dev = Q[:, :2]
    return dev, np.floor(dev + 0.5).astype(int)


def screen_to_model(pix, window, screen):
    """Inverse mapping (pixel -> model) used to measure display error."""
    xmin, xmax, ymin, ymax = window
    W, H = screen
    p = np.atleast_2d(np.asarray(pix, float))
    x = xmin + p[:, 0] * (xmax - xmin) / (W - 1)
    y = ymax - p[:, 1] * (ymax - ymin) / (H - 1)
    return np.c_[x, y]


# ---- Lecture 02: line rasterisation -------------------------------------------------
def dda_line(p0, p1):
    u0, v0 = float(_rnd(p0[0])), float(_rnd(p0[1]))
    u1, v1 = float(_rnd(p1[0])), float(_rnd(p1[1]))
    du, dv = u1 - u0, v1 - v0
    steps = int(max(abs(du), abs(dv)))
    if steps == 0:
        return [(int(u0), int(v0))]
    us, vs = du / steps, dv / steps
    u, v, out = u0, v0, []
    for _ in range(steps + 1):
        out.append((_rnd(u), _rnd(v)))
        u += us
        v += vs
    return out


def bresenham_line(p0, p1):
    """Integer-only Bresenham/midpoint line for all octants (lecture 02 algorithm)."""
    u0, v0 = _rnd(p0[0]), _rnd(p0[1])
    u1, v1 = _rnd(p1[0]), _rnd(p1[1])
    du, dv = abs(u1 - u0), abs(v1 - v0)
    su = (u1 > u0) - (u1 < u0)
    sv = (v1 > v0) - (v1 < v0)
    u, v = u0, v0
    pix = [(u, v)]
    if du >= dv:
        err = 2 * dv - du
        for _ in range(du):
            u += su
            if err >= 0:
                v += sv
                err -= 2 * du
            err += 2 * dv
            pix.append((u, v))
    else:
        err = 2 * du - dv
        for _ in range(dv):
            v += sv
            if err >= 0:
                u += su
                err -= 2 * dv
            err += 2 * du
            pix.append((u, v))
    return pix


# ---- Lecture 03: circle and ellipse (midpoint algorithm, screen coords v downward) --
def midpoint_circle(uc, vc, r):
    uh, vh, R = _rnd(uc), _rnd(vc), _rnd(r)
    du, dv, p = 0, -R, 1 - R
    pix = set()
    while du <= -dv:
        for a, b in ((du, dv), (-du, dv), (du, -dv), (-du, -dv),
                     (dv, du), (-dv, du), (dv, -du), (-dv, -du)):
            pix.add((uh + a, vh + b))
        if p < 0:                       # midpoint inside  -> E
            p += 2 * du + 3
            du += 1
        else:                           # midpoint outside -> SE
            p += 2 * du + 2 * dv + 5
            du += 1
            dv += 1
    return sorted(pix)


def midpoint_ellipse(uc, vc, A, B):
    """Midpoint ellipse, four-way symmetry, two regions (slope magnitude < 1, then > 1)."""
    uh, vh, A, B = _rnd(uc), _rnd(vc), max(_rnd(A), 1), max(_rnd(B), 1)
    a2, b2 = A * A, B * B
    pix = set()

    def plot4(x, y):
        for sx in (1, -1):
            for sy in (1, -1):
                pix.add((uh + sx * x, vh + sy * y))

    x, y = 0, B
    d1 = b2 - a2 * B + 0.25 * a2
    dx, dy = 2 * b2 * x, 2 * a2 * y
    while dx < dy:                                   # region 1 (shallow)
        plot4(x, y)
        if d1 < 0:
            x += 1; dx += 2 * b2; d1 += dx + b2
        else:
            x += 1; y -= 1; dx += 2 * b2; dy -= 2 * a2; d1 += dx - dy + b2
    d2 = b2 * (x + 0.5) ** 2 + a2 * (y - 1) ** 2 - a2 * b2
    while y >= 0:                                    # region 2 (steep)
        plot4(x, y)
        if d2 > 0:
            y -= 1; dy -= 2 * a2; d2 += a2 - dy
        else:
            y -= 1; x += 1; dx += 2 * b2; dy -= 2 * a2; d2 += dx - dy + a2
    return sorted(pix)


# ---- Lecture 04: polygons ------------------------------------------------------------
def polygon_signed_area(V):
    """Shoelace formula (a 2x2 determinant per edge). Mathematical x-y plane:
    positive = counter-clockwise.  (In screen u-v coordinates the sign flips.)"""
    V = np.asarray(V, float)
    x, y = V[:, 0], V[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def polygon_orientation(V):
    a = polygon_signed_area(V)
    return "CCW" if a > 0 else ("CW" if a < 0 else "degenerate")


def point_in_polygon(pt, V, tol=1e-9):
    """Odd-even ray casting with the half-open rule; returns 'inside'/'outside'/'boundary'."""
    x, y = float(pt[0]), float(pt[1])
    n = len(V)
    inside = False
    for i in range(n):
        x1, y1 = V[i]
        x2, y2 = V[(i + 1) % n]
        cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        scale = abs(x2 - x1) + abs(y2 - y1) + 1.0
        if (abs(cross) <= tol * scale and min(x1, x2) - tol <= x <= max(x1, x2) + tol
                and min(y1, y2) - tol <= y <= max(y1, y2) + tol):
            return "boundary"
        if (y1 > y) != (y2 > y):                     # half-open: handles vertex hits
            xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if xi > x:
                inside = not inside
    return "inside" if inside else "outside"


def winding_number(pt, V):
    x, y = float(pt[0]), float(pt[1])
    wn, n = 0, len(V)
    for i in range(n):
        x1, y1 = V[i]
        x2, y2 = V[(i + 1) % n]
        left = (x2 - x1) * (y - y1) - (x - x1) * (y2 - y1)
        if y1 <= y < y2 and left > 0:
            wn += 1
        elif y2 <= y < y1 and left < 0:
            wn -= 1
    return wn


def arrange_contours(contours):
    """Contour organisation: nesting depth by point-in-polygon, then outer contours CCW and
    holes CW.  Returns list of dicts {poly, depth, parent}."""
    info = []
    for i, c in enumerate(contours):
        probe = c[0]
        containers = [j for j, d in enumerate(contours)
                      if j != i and point_in_polygon(probe, d) == "inside"]
        info.append(containers)
    out = []
    for i, c in enumerate(contours):
        depth = len(info[i])
        parent = max(info[i], key=lambda j: len(info[j])) if info[i] else None
        poly = np.asarray(c, float)
        want_ccw = (depth % 2 == 0)
        if (polygon_signed_area(poly) > 0) != want_ccw:
            poly = poly[::-1].copy()
        out.append({"poly": poly, "depth": depth, "parent": parent})
    return out


def scanline_fill(contours):
    """Even-odd scan-line fill of one or more contours (holes handled by parity).
    Returns spans (v, u_start, u_end) on integer scan lines (half-open vertex rule)."""
    edges = []
    for V in contours:
        n = len(V)
        for i in range(n):
            (x1, y1), (x2, y2) = V[i], V[(i + 1) % n]
            if y1 != y2:
                edges.append((x1, y1, x2, y2))
    if not edges:
        return []
    ys = [e[1] for e in edges] + [e[3] for e in edges]
    spans = []
    for y in range(int(math.ceil(min(ys))), int(math.floor(max(ys))) + 1):
        xs = sorted(x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                    for x1, y1, x2, y2 in edges if (y1 > y) != (y2 > y))
        for a, b in zip(xs[0::2], xs[1::2]):
            u0, u1 = int(math.ceil(a)), int(math.floor(b))
            if u1 >= u0:
                spans.append((y, u0, u1))
    return spans


# ---- Lecture 05: Bezier and B-spline -------------------------------------------------
def bezier_point(P, t):
    """de Casteljau (repeated linear interpolation)."""
    Q = np.array(P, float)
    for _ in range(len(Q) - 1):
        Q = (1 - t) * Q[:-1] + t * Q[1:]
    return Q[0]


def bezier_bernstein(P, t):
    P = np.asarray(P, float)
    n = len(P) - 1
    return sum(math.comb(n, i) * t ** i * (1 - t) ** (n - i) * P[i] for i in range(n + 1))


def clamped_knots(n, p):
    """Clamped uniform knot vector on [0, 1] for n control points, degree p."""
    inner = np.arange(1, n - p) / (n - p)
    return np.r_[np.zeros(p + 1), inner, np.ones(p + 1)]


def bspline_basis(U, p, u):
    """Cox-de Boor basis matrix, shape (len(u), n) with n = len(U) - p - 1."""
    U = np.asarray(U, float)
    u = np.atleast_1d(np.asarray(u, float))
    m = len(U)
    N = np.zeros((len(u), m - 1))
    for i in range(m - 1):
        N[:, i] = ((u >= U[i]) & (u < U[i + 1])).astype(float)
    last = int(np.nonzero(U < U[-1])[0].max())       # close the right end of the interval
    at_end = u >= U[-1]
    N[at_end, :] = 0.0
    N[at_end, last] = 1.0
    for k in range(1, p + 1):
        Nk = np.zeros((len(u), m - 1 - k))
        for i in range(m - 1 - k):
            d1, d2 = U[i + k] - U[i], U[i + k + 1] - U[i + 1]
            a = (u - U[i]) / d1 * N[:, i] if d1 > 0 else 0.0
            b = (U[i + k + 1] - u) / d2 * N[:, i + 1] if d2 > 0 else 0.0
            Nk[:, i] = a + b
        N = Nk
    return N


def bspline_eval(P, U, p, u):
    return bspline_basis(U, p, u) @ np.asarray(P, float)


# ---- Lecture 08: STL -----------------------------------------------------------------
def facet_normals(tri):
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    ln[ln == 0] = 1.0
    return n / ln


def write_stl_ascii(path, tri, name="autoduct"):
    tri = np.asarray(tri, float)
    nrm = facet_normals(tri)
    with open(path, "w") as f:
        f.write("solid %s\n" % name)
        for n, t in zip(nrm, tri):
            f.write("  facet normal %.6e %.6e %.6e\n    outer loop\n" % tuple(n))
            for v in t:
                f.write("      vertex %.6e %.6e %.6e\n" % tuple(v))
            f.write("    endloop\n  endfacet\n")
        f.write("endsolid %s\n" % name)


def write_stl_binary(path, tri, header="AutoDuct binary STL"):
    """80-byte header + uint32 count + 50 bytes per facet (normal, 3 vertices, 2-byte 0)."""
    tri = np.asarray(tri, float)
    nrm = facet_normals(tri)
    with open(path, "wb") as f:
        f.write(header.encode("ascii", "replace")[:80].ljust(80, b" "))
        f.write(struct.pack("<I", len(tri)))
        rec = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        rec["n"], rec["v"] = nrm, tri
        f.write(rec.tobytes())


def read_stl(path):
    """Auto-detects binary vs ASCII (binary iff size == 84 + 50*count)."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        data = f.read()
    if size >= 84:
        count = struct.unpack("<I", data[80:84])[0]
        if size == 84 + 50 * count:
            rec = np.frombuffer(data, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")],
                                count=count, offset=84)
            return rec["v"].astype(float)
    toks = data.decode("ascii", "ignore").split()
    verts = [float(toks[i + k]) for i, t in enumerate(toks) if t == "vertex" for k in (1, 2, 3)]
    return np.array(verts, float).reshape(-1, 3, 3)


def write_obj(path, V, F):
    with open(path, "w") as f:
        f.write("# AutoDuct OBJ\n")
        for v in V:
            f.write("v %.6f %.6f %.6f\n" % tuple(v))
        for a, b, c in F:
            f.write("f %d %d %d\n" % (a + 1, b + 1, c + 1))


# =====================================================================================
#  LEVEL 2  -  ADVANCED FUNCTIONS
# =====================================================================================

def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("zero-length direction vector")
    return v / n


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


# ---- B-spline derivatives and curvature ---------------------------------------------
def bspline_deriv_ctrl(P, U, p):
    """Control points / knots / degree of the derivative curve."""
    P = np.asarray(P, float)
    Q = np.zeros((len(P) - 1, P.shape[1]))
    for i in range(len(P) - 1):
        d = U[i + p + 1] - U[i + 1]
        Q[i] = p * (P[i + 1] - P[i]) / d if d > 0 else 0.0
    return Q, np.asarray(U)[1:-1], p - 1


def bspline_derivative(P, U, p, u, order=1):
    Q, V, q = np.asarray(P, float), np.asarray(U, float), p
    for _ in range(order):
        Q, V, q = bspline_deriv_ctrl(Q, V, q)
    if q < 0:
        return np.zeros((len(np.atleast_1d(u)), Q.shape[1]))
    return bspline_basis(V, q, u) @ Q


def curvature(d1, d2):
    """kappa = |C' x C''| / |C'|^3 for space curves."""
    cr = np.linalg.norm(np.cross(d1, d2), axis=1)
    sp = np.linalg.norm(d1, axis=1)
    return cr / np.maximum(sp ** 3, 1e-18)


# ---- Rotation-minimising (parallel-transport) frames ---------------------------------
def rotation_minimizing_frames(X, T, r0):
    """Double-reflection method (Wang et al. 2008).  X: points, T: unit tangents, r0: first
    'up' vector.  Returns R (up) so that A = R x T and (A, R, T) is right-handed and
    orthonormal, with the least possible twist around the path (Frenet frames can flip or
    spin at inflection points and straight runs)."""
    n = len(X)
    R = np.zeros((n, 3))
    r = r0 - np.dot(r0, T[0]) * T[0]
    R[0] = r / np.linalg.norm(r)
    for i in range(n - 1):
        v1 = X[i + 1] - X[i]
        c1 = float(v1 @ v1)
        if c1 < 1e-18:
            R[i + 1] = R[i]
            continue
        rL = R[i] - (2.0 / c1) * float(v1 @ R[i]) * v1
        tL = T[i] - (2.0 / c1) * float(v1 @ T[i]) * v1
        v2 = T[i + 1] - tL
        c2 = float(v2 @ v2)
        r1 = rL - (2.0 / c2) * float(v2 @ rL) * v2 if c2 > 1e-18 else rL
        r1 = r1 - np.dot(r1, T[i + 1]) * T[i + 1]     # re-orthogonalise against drift
        R[i + 1] = r1 / np.linalg.norm(r1)
    return R


def twist_to_target(R, T, s, target_up):
    """Distribute the residual roll between the transported end frame and the required
    outlet orientation smoothly along the path (smoothstep in arc length).
    Returns (R_corrected, total_roll_angle_rad)."""
    tu = target_up - np.dot(target_up, T[-1]) * T[-1]
    if np.linalg.norm(tu) < 1e-9:
        return R, 0.0
    tu = tu / np.linalg.norm(tu)
    S_end = np.cross(T[-1], R[-1])                     # R rotated +90 deg about T
    psi = math.atan2(float(tu @ S_end), float(tu @ R[-1]))
    ang = psi * smoothstep(s / s[-1])
    c, sn = np.cos(ang)[:, None], np.sin(ang)[:, None]
    R2 = R * c + np.cross(T, R) * sn                   # Rodrigues rotation about T
    R2 /= np.linalg.norm(R2, axis=1, keepdims=True)
    return R2, psi


# ---- Cross-section outlines, matching, tessellation ---------------------------------
def resample_closed(P, N):
    """Resample a closed polyline at N points equally spaced in arc length."""
    P = np.asarray(P, float)
    if not np.allclose(P[0], P[-1]):
        P = np.vstack([P, P[:1]])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    P = P[np.r_[True, seg > 1e-12]]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.linspace(0.0, s[-1], N, endpoint=False)
    return np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]


# ---- custom (user-drawn) sections ---------------------------------------------------
def _segments_cross(p1, p2, q1, q2):
    """Proper intersection of segments p1p2 and q1q2 (shared end points do not count)."""
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    d1, d2 = orient(q1, q2, p1), orient(q1, q2, p2)
    d3, d4 = orient(p1, p2, q1), orient(p1, p2, q2)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def polygon_self_intersects(P):
    n = len(P)
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue                                      # neighbours share a vertex
            if _segments_cross(a, b, P[j], P[(j + 1) % n]):
                return True
    return False


def polygon_centroid(P):
    P = np.asarray(P, float)
    x, y = P[:, 0], P[:, 1]
    cr = x * np.roll(y, -1) - np.roll(x, -1) * y
    A = 0.5 * cr.sum()
    return np.array([((x + np.roll(x, -1)) * cr).sum(), ((y + np.roll(y, -1)) * cr).sum()]) / (6.0 * A)


def chaikin(P, iters=4):
    """Chaikin corner cutting on a closed polygon (converges to a quadratic B-spline)."""
    P = np.asarray(P, float)
    for _ in range(iters):
        nxt = np.roll(P, -1, axis=0)
        out = np.empty((2 * len(P), 2))
        out[0::2] = 0.75 * P + 0.25 * nxt
        out[1::2] = 0.25 * P + 0.75 * nxt
        P = out
    return P


def _point_segment_dist(Q, A, B):
    """Distance from every point in Q (m,2) to every segment A[i]B[i] (n,2) -> (m, n)."""
    AB = B - A
    L2 = np.maximum(np.einsum("ij,ij->i", AB, AB), 1e-18)
    t = np.clip(((Q[:, None, :] - A[None]) * AB[None]).sum(axis=2) / L2[None], 0.0, 1.0)
    proj = A[None] + t[..., None] * AB[None]
    return np.linalg.norm(Q[:, None, :] - proj, axis=2)


def offset_polygon(P, d):
    """Inward offset of a CCW simple polygon by distance d (mitred corners, miter limit 4 d).
    Raises ValueError if the wall does not fit inside the shape."""
    P = np.asarray(P, float)
    E = np.roll(P, -1, axis=0) - P
    keep = np.linalg.norm(E, axis=1) > 1e-9
    P = P[keep]
    E = np.roll(P, -1, axis=0) - P
    T = E / np.linalg.norm(E, axis=1, keepdims=True)
    Nin = np.c_[-T[:, 1], T[:, 0]]                              # left normal = inward for CCW
    out = np.zeros_like(P)
    for i in range(len(P)):
        t1, t2 = T[i - 1], T[i]
        p1, p2 = P[i] + d * Nin[i - 1], P[i] + d * Nin[i]
        den = t1[0] * t2[1] - t1[1] * t2[0]
        if abs(den) < 1e-9:
            q = p2
        else:
            w = p2 - p1
            q = p1 + (w[0] * t2[1] - w[1] * t2[0]) / den * t1
        v = q - P[i]
        if np.linalg.norm(v) > 4.0 * d:                         # miter limit for needle-sharp corners
            q = P[i] + v * (4.0 * d / np.linalg.norm(v))
        out[i] = q
    # Where a convex corner is rounder than the wall is thick, the mitred offset folds back on itself
    # ("swallowtail"); those vertices end up closer than d to the outer wall and are not part of the true
    # offset curve, so they are dropped. If most of the outline disappears, the shape is too thin.
    dist = _point_segment_dist(out, P, np.roll(P, -1, axis=0)).min(axis=1)
    good = dist >= 0.97 * d
    if good.sum() < 3 or good.mean() < 0.5:
        raise ValueError("wall thickness %.2f mm does not fit inside the narrow parts of the custom section" % d)
    out = out[good]
    if polygon_signed_area(out) <= 0 or any(point_in_polygon(q, P) == "outside"
                                            for q in out[::max(len(out) // 64, 1)]):
        raise ValueError("wall thickness %.2f mm is too large for this custom section" % d)
    return out


def custom_outline(sec):
    """Clean, CCW, (optionally centred and smoothed) outline of a custom section from sec['points']."""
    pts = np.asarray(sec.get("points", []), float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        raise ValueError("a custom section needs at least 3 points [x, y] (mm)")
    if not np.all(np.isfinite(pts)):
        raise ValueError("custom section points must be numbers")
    if np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    d = np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1)
    pts = pts[d > 1e-9]
    if len(pts) < 3 or abs(polygon_signed_area(pts)) < 1e-6:
        raise ValueError("the custom section points do not enclose an area")
    if polygon_self_intersects(pts):
        raise ValueError("the edges of the custom section cross each other")
    if polygon_signed_area(pts) < 0:
        pts = pts[::-1].copy()
    if sec.get("center", True):
        pts = pts - polygon_centroid(pts)
    if sec.get("smooth", False):
        pts = chaikin(pts, 4)
    return pts


def section_size(sec):
    """(width, height) of the outer section in mm."""
    if sec.get("kind") == "custom":
        P = custom_outline(sec)
        return float(np.ptp(P[:, 0])), float(np.ptp(P[:, 1]))
    w = float(sec["w"])
    return w, float(sec.get("h", w)) if sec.get("kind", "circle") != "circle" else w


def section_outline(sec, N, inset=0.0):
    """CCW outline (N points) of a section; first point on the +X axis.
    kind: circle (w = diameter) | ellipse (w, h) | rect (w, h, corner radius) | custom (points).
    inset > 0 gives the inner wall (exact offset for circle/rect/custom; ellipse uses a-t, b-t)."""
    kind = sec.get("kind", "circle")
    if kind == "custom":
        P = custom_outline(sec)
        if inset > 0:
            P = offset_polygon(P, inset)
        start = int(np.argmin(np.abs(np.arctan2(P[:, 1], P[:, 0]))))   # vertex closest to the +X axis
        return resample_closed(np.roll(P, -start, axis=0), N)
    w = float(sec["w"])
    h = float(sec.get("h", w))
    a0, b0 = w / 2.0, (w / 2.0 if kind == "circle" else h / 2.0)
    a, b = a0 - inset, b0 - inset
    if min(a, b) <= 0:
        raise ValueError("wall thickness %.2f mm is too large for a %s section %.1f x %.1f"
                         % (inset, kind, w, h))
    if kind in ("circle", "ellipse"):
        th = np.linspace(0.0, 2.0 * np.pi, 1441)
        dense = np.c_[a * np.cos(th), b * np.sin(th)]
    elif kind == "rect":
        rc_out = min(float(sec.get("corner", 0.0)), a0, b0)
        rc = max(rc_out - inset, 0.0)
        pts = [(a, 0.0)]
        for cx, cy, ang0 in ((a - rc, b - rc, 0), (-(a - rc), b - rc, 90),
                             (-(a - rc), -(b - rc), 180), (a - rc, -(b - rc), 270)):
            if rc > 0:
                ang = np.deg2rad(ang0 + np.linspace(0, 90, 24))
                pts += list(zip(cx + rc * np.cos(ang), cy + rc * np.sin(ang)))
            else:
                pts.append((cx, cy))
        pts.append((a, 0.0))
        dense = np.array(pts)
    else:
        raise ValueError("unknown section kind: %s" % kind)
    return resample_closed(dense, N)


def match_sections(A, B):
    """Loft correspondence: bring outline B into the same orientation as A and choose the
    cyclic start index that minimises the summed squared point distances.
    Returns (B_matched, shift, flipped)."""
    flipped = (polygon_signed_area(A) > 0) != (polygon_signed_area(B) > 0)
    Bf = B[::-1] if flipped else B
    best, shift = None, 0
    for s in range(len(Bf)):
        d = float(np.sum((np.roll(Bf, -s, axis=0) - A) ** 2))
        if best is None or d < best:
            best, shift = d, s
    return np.roll(Bf, -shift, axis=0), shift, flipped


def apply_match(B, shift, flipped):
    Bf = B[::-1] if flipped else B
    return np.roll(Bf, -shift, axis=0)


def chord_segments(R, chord_tol):
    """Segments needed so the sagitta of a circle of radius R stays below chord_tol:
    h = R(1 - cos(pi/n))  ->  n >= pi / arccos(1 - h/R)."""
    return int(math.ceil(math.pi / math.acos(1.0 - min(chord_tol / R, 0.999))))


def choose_tessellation(r_ext, rc_min, length, chord_tol, ang_tol):
    """Points per ring N (chord + angle tolerance) and stations K along the path."""
    N = max(chord_segments(r_ext, chord_tol), int(math.ceil(2 * math.pi / ang_tol)), 16)
    N = 4 * int(math.ceil(N / 4))
    if np.isfinite(rc_min) and rc_min > 0:
        ds = min(math.sqrt(8.0 * rc_min * chord_tol), rc_min * ang_tol)
    else:
        ds = length / 24.0
    K = int(np.clip(math.ceil(length / ds) + 1, 24, 400))
    return min(N, 400), K


# ---- Obstacles: signed distance functions --------------------------------------------
def sdf_obstacles(pts, obstacles):
    """Signed distance (mm) from points to the nearest keep-out volume (negative inside)."""
    pts = np.atleast_2d(pts)
    if not obstacles:
        return np.full(len(pts), 1e9)
    out = np.full(len(pts), np.inf)
    for ob in obstacles:
        if ob["type"] == "box":
            lo, hi = np.array(ob["min"], float), np.array(ob["max"], float)
            c, h = (lo + hi) / 2.0, (hi - lo) / 2.0
            q = np.abs(pts - c) - h
            d = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)
        elif ob["type"] == "sphere":
            d = np.linalg.norm(pts - np.array(ob["c"], float), axis=1) - float(ob["r"])
        else:
            raise ValueError("unknown obstacle type %s" % ob["type"])
        out = np.minimum(out, d)
    return out


def sdf_gradient(pts, obstacles, eps=0.5):
    g = np.zeros_like(pts)
    for ax in range(3):
        e = np.zeros(3)
        e[ax] = eps
        g[:, ax] = (sdf_obstacles(pts + e, obstacles) - sdf_obstacles(pts - e, obstacles)) / (2 * eps)
    n = np.linalg.norm(g, axis=1)
    bad = n < 1e-9
    g[bad] = np.array([0.0, 0.0, 1.0])
    n[bad] = 1.0
    return g / n[:, None]


# ---- Mesh validation ------------------------------------------------------------------
def weld_vertices(tri, tol=1e-4):
    """STL stores every vertex once per facet; weld identical vertices -> (V, F)."""
    pts = np.asarray(tri, float).reshape(-1, 3)
    key = np.round(pts / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    return pts[first], inv.reshape(-1, 3)


def mesh_checks(V, F):
    """Watertight / orientation / topology checks and the signed volume."""
    V, F = np.asarray(V, float), np.asarray(F)
    nv = len(V)
    a, b, c = F[:, 0].astype(np.int64), F[:, 1].astype(np.int64), F[:, 2].astype(np.int64)
    d = np.concatenate([a * nv + b, b * nv + c, c * nv + a])         # directed edges
    r = np.concatenate([b * nv + a, c * nv + b, a * nv + c])         # reverse edges
    dup = len(d) - len(np.unique(d))
    unmatched = int(np.sum(~np.isin(d, r)))
    n_edges = len(d) // 2
    tri = V[F]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(cr, axis=1)
    v6 = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))   # 6 x signed tetra volume
    vol = float(np.sum(v6)) / 6.0
    # centre of mass of the solid: volume-weighted centroids of the tetrahedra (origin, a, b, c)
    if abs(vol) > 1e-12:
        cen = (v6[:, None] * (tri[:, 0] + tri[:, 1] + tri[:, 2])).sum(axis=0) / (4.0 * float(np.sum(v6)))
    else:
        cen = tri.reshape(-1, 3).mean(axis=0)
    return {
        "triangles": int(len(F)),
        "vertices": int(nv),
        "edges": int(n_edges),
        "watertight": bool(dup == 0 and unmatched == 0),
        "duplicate_directed_edges": int(dup),
        "unmatched_edges": unmatched,
        "euler_characteristic": int(nv - n_edges + len(F)),
        "degenerate_triangles": int(np.sum(area < 1e-12)),
        "surface_area_mm2": float(area.sum()),
        "volume_mm3": vol,
        "outward_orientation": bool(vol > 0),
        "centroid_mm": [float(c) for c in cen],
    }


# =====================================================================================
#  LEVEL 3  -  AUTOMATION: ROUTE, GENERATE, CHECK, REPORT
# =====================================================================================

DEFAULT_CFG = {
    "name": "duct",
    "inlet": {"pos": [0, 0, 0], "dir": [1, 0, 0], "up": [0, 0, 1],
              "section": {"kind": "circle", "w": 60}},
    "outlet": {"pos": [300, 0, 0], "dir": [1, 0, 0], "up": [0, 0, 1],
               "section": {"kind": "circle", "w": 60}},
    "wall": 1.6,                     # mm, printed wall thickness
    "min_wall": 1.2,                 # mm, printability rule
    "straight_in": 30.0,             # mm, length of the straight run at the inlet flange
    "straight_out": 30.0,            # mm, length of the straight run at the outlet flange
    "n_ctrl": 9,                     # B-spline control points (>= 5)
    "degree": 3,
    "clearance_gap": 5.0,            # mm, minimum air gap to any keep-out volume
    "min_bend_factor": 1.5,          # min centre-line radius = factor * largest section dimension
    "max_iter": 600,
    "transition": [0.2, 0.8],        # path fractions over which the loft changes section
    "auto_transition": True,         # lengthen the transition if the diffuser angle is exceeded
    "max_diffuser_half_angle_deg": 7.0,
    "align_outlet_up": True,
    "chord_tol": 0.05,               # mm, STL deviation (chord height) tolerance
    "angle_tol_deg": 5.0,            # deg, STL angle tolerance between neighbouring facets
    "density_g_cm3": 1.04,           # ABS
    "obstacles": [],
}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def route_centerline(cfg, rreq, Rreq):
    """Constraint-driven centre-line design (multi-start local repair).

    The centre-line is a clamped B-spline.  Control point 0 / n-1 are the flange centres; points
    1 / n-2 are pinned to the inlet / outlet ray (they may slide outwards, never closer than the
    requested straight run), so position, direction and a straight run are always honoured.

    Repair loop for one starting polygon:
      * clearance repair - every curve sample closer than rreq to a keep-out volume is pushed
        along the signed-distance gradient; the push is shared among control points by their
        B-spline basis weights (local control);
      * bend repair - if the minimum radius is below Rreq, the free control points are
        Laplacian-smoothed (the convex-hull property keeps the curve inside the polygon).
    Starting polygons: straight chord, or the elbow through the point where the inlet and outlet
    rays meet, each plus lateral 'bump' variants (up/down/left/right).  The shortest feasible
    candidate wins; if none is feasible, the least-violating one is returned."""
    p, nc = int(cfg["degree"]), int(cfg["n_ctrl"])
    if p < 2 or nc < max(p + 1, 5):
        raise ValueError("need degree >= 2 and n_ctrl >= max(degree+1, 5)")
    inl, out, obs = cfg["inlet"], cfg["outlet"], cfg["obstacles"]
    p0, p1 = np.array(inl["pos"], float), np.array(out["pos"], float)
    d0, d1 = _unit(inl["dir"]), _unit(out["dir"])
    U = clamped_knots(nc, p)
    u_s = np.linspace(0, 1, 301)
    Nb = bspline_basis(U, p, u_s)
    V1 = U[1:-1]
    V2 = V1[1:-1]
    B1, B2 = bspline_basis(V1, p - 1, u_s), bspline_basis(V2, p - 2, u_s)
    free = np.arange(1, nc - 1)

    def pin_rays(Q):
        l0 = max(float((Q[1] - p0) @ d0), float(cfg["straight_in"]))
        l1 = max(float((p1 - Q[-2]) @ d1), float(cfg["straight_out"]))
        Q[1], Q[-2] = p0 + l0 * d0, p1 - l1 * d1
        return Q

    def base_polyline():
        a_pt, b_pt = p0 + d0 * cfg["straight_in"], p1 - d1 * cfg["straight_out"]
        poly = [a_pt, b_pt]
        if np.linalg.norm(np.cross(d0, d1)) > 1e-6:      # elbow: closest points of the two rays
            A = np.array([[d0 @ d0, d0 @ d1], [-(d0 @ d1), -(d1 @ d1)]])
            a_, b_ = np.linalg.solve(A, -np.array([(p0 - p1) @ d0, (p0 - p1) @ d1]))
            if a_ >= cfg["straight_in"] and b_ >= cfg["straight_out"]:
                poly = [a_pt, 0.5 * ((p0 + a_ * d0) + (p1 - b_ * d1)), b_pt]
        return poly

    def initial(poly, bump_dir, amp):
        P = np.zeros((nc, 3))
        P[0], P[-1] = p0, p1
        seg = np.array([np.linalg.norm(poly[i + 1] - poly[i]) for i in range(len(poly) - 1)])
        cum = np.r_[0.0, np.cumsum(seg)]
        for j in range(1, nc - 1):
            t = cum[-1] * (j - 1) / (nc - 3)
            q = min(int(np.searchsorted(cum, t, side="right")) - 1, len(poly) - 2)
            P[j] = poly[q] + (poly[q + 1] - poly[q]) * (t - cum[q]) / max(seg[q], 1e-12)
            if bump_dir is not None and 2 <= j <= nc - 3:
                P[j] += amp * math.sin(math.pi * (j - 1) / (nc - 3)) * bump_dir
        return pin_rays(P)

    def repair(P):
        best = (1e18, P.copy(), 0)
        since, feasible, it = 0, False, 0
        for it in range(int(cfg["max_iter"])):
            C = Nb @ P
            Q1, _, _ = bspline_deriv_ctrl(P, U, p)
            Q2, _, _ = bspline_deriv_ctrl(Q1, V1, p - 1)
            Rmin = 1.0 / max(float(curvature(B1 @ Q1, B2 @ Q2).max()), 1e-12)
            viol = rreq - sdf_obstacles(C, obs)
            cv, bv = max(float(viol.max()), 0.0), max(Rreq - Rmin, 0.0)
            score = cv / rreq + bv / Rreq
            if score < best[0] - 1e-4:
                best, since = (score, P.copy(), it), 0
            else:
                since += 1
            if cv <= 0 and bv <= 0:
                return {"P": P, "feasible": True, "score": 0.0, "it": it}
            if since > 60:
                break
            newP = P.copy()
            if cv > 0:
                idx = np.where(viol > 0)[0]
                g = sdf_gradient(C[idx], obs)
                delta = (viol[idx] + 0.5)[:, None] * g
                Nbs = Nb[idx]
                cc = 1.0 / np.sum(Nbs ** 2, axis=1)
                num = Nbs.T @ (delta * cc[:, None])
                den = np.maximum(Nbs.sum(axis=0), 1e-9)[:, None]
                newP[free] += 0.7 * (num / den)[free]
            if bv > 0:
                newP[free] += 0.5 * ((P[free - 1] + P[free + 1]) / 2.0 - P[free])
            P = pin_rays(newP)
        return {"P": best[1], "feasible": False, "score": best[0], "it": it}

    poly = base_polyline()
    chord = _unit(p1 - p0)
    cands = [(None, 0.0)]
    span = float(np.linalg.norm(p1 - p0))
    if obs:                                           # bump variants only matter with obstacles
        for ax in (np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0])):
            for sgn in (1, -1):
                v = sgn * ax - np.dot(sgn * ax, chord) * chord
                if np.linalg.norm(v) > 0.3:
                    for amp in (0.2 * span, 0.4 * span):
                        cands.append((v / np.linalg.norm(v), amp))
    results = []
    for bd, amp in cands:
        r = repair(initial(poly, bd, amp))
        C = bspline_eval(r["P"], U, p, np.linspace(0, 1, 201))
        r["len"] = float(np.sum(np.linalg.norm(np.diff(C, axis=0), axis=1)))
        results.append(r)
        if r["feasible"] and bd is None:
            break                                     # base guess already works: keep it
    feas = [r for r in results if r["feasible"]]
    pick = min(feas, key=lambda r: r["len"]) if feas else min(results, key=lambda r: r["score"])
    return {"ctrl": pick["P"], "knots": U, "degree": p, "feasible": pick["feasible"],
            "iterations": pick["it"], "best_score": pick["score"], "candidates": len(results)}


def _area_profile(I0, I1, beta):
    inner = (1 - beta)[:, None, None] * I0[None] + beta[:, None, None] * I1[None]
    x, y = inner[..., 0], inner[..., 1]
    return 0.5 * np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1)


def _diffuser_angle(area, s):
    De = np.sqrt(4.0 * area / np.pi)
    dDe = np.gradient(De, s)
    return De, np.degrees(np.arctan(0.5 * np.maximum(dDe, 0.0)))


def generate_duct(user_cfg):
    """Full pipeline.  Returns a result dict (geometry, mesh, metrics, checks)."""
    cfg = _merge(DEFAULT_CFG, user_cfg)
    inl, out, wall = cfg["inlet"], cfg["outlet"], float(cfg["wall"])
    obs = cfg["obstacles"]
    warnings = []

    # --- section extents (also validates the wall thickness) ---
    rad, dchar = [], []
    for sec in (inl["section"], out["section"]):
        o = section_outline(sec, 64)
        section_outline(sec, 64, inset=wall)
        rad.append(float(np.max(np.linalg.norm(o, axis=1))))
        dchar.append(max(section_size(sec)))
    r_ext = max(rad)
    Rreq = float(cfg["min_bend_factor"]) * max(dchar)
    rreq = r_ext + float(cfg["clearance_gap"])

    # --- 1. route the centre-line ---
    route = route_centerline(cfg, rreq, Rreq)
    P, U, p = route["ctrl"], route["knots"], route["degree"]
    u_d = np.linspace(0, 1, 2001)
    C_d = bspline_eval(P, U, p, u_d)
    d1 = bspline_derivative(P, U, p, u_d, 1)
    d2 = bspline_derivative(P, U, p, u_d, 2)
    kap_d = curvature(d1, d2)
    s_d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(C_d, axis=0), axis=1))]
    L = float(s_d[-1])
    Rmin = min(1.0 / max(float(kap_d.max()), 1e-12), 1e6)      # 1e6 mm = effectively straight
    if not route["feasible"]:
        warnings.append("Router could not satisfy all constraints in %d iterations "
                        "(best compromise returned)." % cfg["max_iter"])

    # --- 2. tessellation controls (chord + angle tolerance) ---
    N, K = choose_tessellation(r_ext, Rmin, L, float(cfg["chord_tol"]),
                               math.radians(float(cfg["angle_tol_deg"])))

    # --- 3. stations, tangents, rotation-minimising frames ---
    s_k = np.linspace(0, L, K)
    u_k = np.interp(s_k, s_d, u_d)
    X = bspline_eval(P, U, p, u_k)
    T = bspline_derivative(P, U, p, u_k, 1)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    R = rotation_minimizing_frames(X, T, np.array(inl["up"], float))
    psi = 0.0
    if cfg["align_outlet_up"]:
        R, psi = twist_to_target(R, T, s_k, np.array(out["up"], float))
    A = np.cross(R, T)

    # --- 4. loft: matched outer and inner outlines, blended along the path ---
    O0 = section_outline(inl["section"], N)
    O1, shift, flip = match_sections(O0, section_outline(out["section"], N))
    I0 = section_outline(inl["section"], N, wall)
    I1 = apply_match(section_outline(out["section"], N, wall), shift, flip)
    fa, fb = [float(v) for v in cfg["transition"]]
    lim = float(cfg["max_diffuser_half_angle_deg"])
    while True:
        beta = smoothstep((s_k / L - fa) / max(fb - fa, 1e-6))
        area = _area_profile(I0, I1, beta)
        De, half = _diffuser_angle(area, s_k)
        if half.max() <= lim or not cfg["auto_transition"] or (fa <= 0.02 and fb >= 0.98):
            break
        fa, fb = max(0.02, fa - 0.04), min(0.98, fb + 0.04)
    outer2 = (1 - beta)[:, None, None] * O0[None] + beta[:, None, None] * O1[None]
    inner2 = (1 - beta)[:, None, None] * I0[None] + beta[:, None, None] * I1[None]

    def to3d(o2):
        return X[:, None, :] + o2[..., 0:1] * A[:, None, :] + o2[..., 1:2] * R[:, None, :]

    outer3, inner3 = to3d(outer2), to3d(inner2)

    # --- 5. hollow watertight mesh (outer skin, inner skin reversed, two annular end caps) ---
    k = np.arange(K - 1)[:, None]
    i = np.arange(N)[None, :]
    i1 = (i + 1) % N
    a, b = (k * N + i).ravel(), (k * N + i1).ravel()
    c, d = ((k + 1) * N + i1).ravel(), ((k + 1) * N + i).ravel()
    base = K * N
    f_out = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
    f_in = np.r_[np.c_[a + base, c + base, b + base], np.c_[a + base, d + base, c + base]]
    ii = np.arange(N)
    jj = (ii + 1) % N

    def cap(kk, plus):
        q0, q1 = kk * N + ii, kk * N + jj
        q2, q3 = base + kk * N + jj, base + kk * N + ii
        if plus:
            return np.r_[np.c_[q0, q1, q2], np.c_[q0, q2, q3]]
        return np.r_[np.c_[q0, q2, q1], np.c_[q0, q3, q2]]

    F = np.vstack([f_out, f_in, cap(K - 1, True), cap(0, False)])
    V = np.vstack([outer3.reshape(-1, 3), inner3.reshape(-1, 3)])
    tri = V[F]

    # --- 6. verification ---
    chk = mesh_checks(V, F)
    clear_k = (sdf_obstacles(outer3.reshape(-1, 3), obs).reshape(K, N).min(axis=1)
               if obs else np.full(K, np.nan))
    min_clear = float(np.nanmin(clear_k)) if obs else None
    gap = float(cfg["clearance_gap"])
    checks = [
        ("Mesh is watertight (every edge shared by 2 facets, opposite directions)", chk["watertight"],
         "unmatched=%d, duplicate=%d" % (chk["unmatched_edges"], chk["duplicate_directed_edges"])),
        ("Euler number = 0 (hollow tube is a genus-1 solid)", chk["euler_characteristic"] == 0,
         "chi=%d" % chk["euler_characteristic"]),
        ("Facet orientation outward (signed volume > 0)", chk["outward_orientation"],
         "V=%.0f mm3" % chk["volume_mm3"]),
        ("No degenerate facets", chk["degenerate_triangles"] == 0, str(chk["degenerate_triangles"])),
        ("Minimum bend radius >= required", Rmin >= Rreq - 1e-6,
         "R_min=%s, required=%.1f mm" % (("%.1f mm" % Rmin) if Rmin < 1e5 else "straight", Rreq)),
        ("Diffuser half-angle <= limit", half.max() <= lim + 1e-6,
         "%.2f deg (limit %.1f deg)" % (half.max(), lim)),
        ("Wall thickness >= printable minimum", wall >= float(cfg["min_wall"]) - 1e-9,
         "%.2f mm (min %.2f mm)" % (wall, cfg["min_wall"])),
    ]
    if obs:
        checks.insert(4, ("Clearance to every keep-out volume >= gap", min_clear >= gap - 1e-6,
                          "min=%.2f mm, required=%.1f mm" % (min_clear, gap)))
    for name, ok, det in checks:
        if not ok:
            warnings.append("CHECK FAILED: %s (%s)" % (name, det))

    perim = lambda o: np.sum(np.linalg.norm(o - np.roll(o, -1, axis=0), axis=1))
    Dh = 4.0 * area / np.array([perim(q) for q in inner2])
    dens = float(cfg["density_g_cm3"])
    metrics = {
        "name": cfg["name"],
        "path_length_mm": L,
        "min_bend_radius_mm": Rmin,
        "required_bend_radius_mm": Rreq,
        "router_feasible": bool(route["feasible"]),
        "router_iterations": int(route["iterations"]),
        "router_candidates_tried": int(route["candidates"]),
        "twist_correction_deg": math.degrees(psi),
        "inlet_flow_area_mm2": float(area[0]),
        "outlet_flow_area_mm2": float(area[-1]),
        "area_ratio_out_over_in": float(area[-1] / area[0]),
        "hydraulic_diameter_in_mm": float(Dh[0]),
        "hydraulic_diameter_out_mm": float(Dh[-1]),
        "max_diffuser_half_angle_deg": float(half.max()),
        "transition_fractions_used": [fa, fb],
        "min_clearance_mm": min_clear,
        "points_per_ring": N,
        "stations": K,
        "triangles": chk["triangles"],
        "euler_characteristic": chk["euler_characteristic"],
        "watertight": chk["watertight"],
        "volume_mm3": chk["volume_mm3"],
        "surface_area_mm2": chk["surface_area_mm2"],
        "mass_g_solid_walls": chk["volume_mm3"] / 1000.0 * dens,
        "centre_of_mass_mm": chk["centroid_mm"],
        "bbox_min_mm": V.min(axis=0).tolist(),
        "bbox_max_mm": V.max(axis=0).tolist(),
        "all_checks_passed": all(ok for _, ok, _ in checks),
    }
    return {"cfg": cfg, "ctrl": P, "knots": U, "degree": p, "route": route,
            "C_dense": C_d, "s_dense": s_d, "kappa_dense": kap_d, "u_dense": u_d,
            "s": s_k, "X": X, "T": T, "R": R, "A": A, "beta": beta,
            "outer3": outer3, "inner3": inner3, "outer2": outer2, "inner2": inner2,
            "area": area, "De": De, "half_angle": half, "Dh": Dh, "clear": clear_k,
            "V": V, "F": F, "tri": tri, "metrics": metrics, "checks": checks,
            "warnings": warnings, "r_req": rreq}


def summary_text(res):
    m = res["metrics"]
    lines = ["AutoDuct report: %s" % m["name"], "=" * 60,
             "Centre-line length         : %.1f mm" % m["path_length_mm"],
             "Min bend radius            : %s (required %.1f mm)" % (
                 ("%.1f mm" % m["min_bend_radius_mm"]) if m["min_bend_radius_mm"] < 1e5 else "straight, no bend",
                 m["required_bend_radius_mm"]),
             "Router                     : %s (%d candidate start(s) tried, %d iterations on the winner)" % (
                 "feasible" if m["router_feasible"] else "NOT feasible", m["router_candidates_tried"],
                 m["router_iterations"]),
             "Outlet twist correction    : %.1f deg" % m["twist_correction_deg"],
             "Flow area in -> out        : %.0f -> %.0f mm2 (ratio %.2f)" % (
                 m["inlet_flow_area_mm2"], m["outlet_flow_area_mm2"], m["area_ratio_out_over_in"]),
             "Hydraulic diameter in/out  : %.1f / %.1f mm" % (
                 m["hydraulic_diameter_in_mm"], m["hydraulic_diameter_out_mm"]),
             "Max diffuser half-angle    : %.2f deg" % m["max_diffuser_half_angle_deg"]]
    if m["min_clearance_mm"] is not None:
        lines.append("Min clearance to obstacles : %.2f mm" % m["min_clearance_mm"])
    lines += ["Tessellation               : %d points/ring x %d stations = %d triangles" % (
                  m["points_per_ring"], m["stations"], m["triangles"]),
              "Volume / mass (solid wall) : %.0f mm3 / %.1f g" % (m["volume_mm3"], m["mass_g_solid_walls"]),
              "Centre of mass (x, y, z)   : (%.1f, %.1f, %.1f) mm" % tuple(m["centre_of_mass_mm"]),
              "", "Checks:"]
    for name, ok, det in res["checks"]:
        lines.append("  [%s] %s  -  %s" % ("PASS" if ok else "FAIL", name, det))
    if res["warnings"]:
        lines += ["", "Warnings:"] + ["  - " + w for w in res["warnings"]]
    return "\n".join(lines)


# ---- raster preview of a cross-section using the Level-1 functions ---------------------
def raster_section(outer, inner, half, size=241):
    """Model outline -> screen mapping (equal scale) -> scan-line fill of the wall ring
    (even-odd, hole by parity) -> Bresenham outlines.  0 empty, 1 wall, 2 outer edge, 3 inner edge."""
    window, screen = (-half, half, -half, half), (size, size)
    dev_o, pix_o = model_to_screen(outer, window, screen)
    dev_i, pix_i = model_to_screen(inner, window, screen)
    img = np.zeros((size, size), int)
    for v, u0, u1 in scanline_fill([dev_o, dev_i]):
        if 0 <= v < size:
            img[v, max(u0, 0):min(u1, size - 1) + 1] = 1
    for pix, val in ((pix_o, 2), (pix_i, 3)):
        n = len(pix)
        for q in range(n):
            for (u, v) in bresenham_line(pix[q], pix[(q + 1) % n]):
                if 0 <= u < size and 0 <= v < size:
                    img[v, u] = val
    return img


# ---- report figure -----------------------------------------------------------------------
def build_report_figure(res):
    from matplotlib.figure import Figure
    from matplotlib.colors import ListedColormap
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from matplotlib.patches import Rectangle, Circle

    cfg, m = res["cfg"], res["metrics"]
    obs = cfg["obstacles"]
    fig = Figure(figsize=(17, 10.5), dpi=100)
    gs = fig.add_gridspec(3, 4, hspace=0.38, wspace=0.55, left=0.045, right=0.985,
                          top=0.93, bottom=0.05)
    status = "ALL CHECKS PASSED" if m["all_checks_passed"] else "CHECKS FAILED - see report"
    fig.suptitle("AutoDuct - %s     [%s]" % (m["name"], status), fontsize=14, fontweight="bold",
                 color=("#1a7f37" if m["all_checks_passed"] else "#b42318"))

    outer, X, P = res["outer3"], res["X"], res["ctrl"]
    K, N = outer.shape[0], outer.shape[1]
    step = max(K // 45, 1)

    def box_corners(lo, hi):
        lo, hi = np.array(lo, float), np.array(hi, float)
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])

    # 3-D view
    ax = fig.add_subplot(gs[0:2, 0:2], projection="3d")
    for kk in range(0, K, step):
        r = np.vstack([outer[kk], outer[kk, :1]])
        ax.plot(r[:, 0], r[:, 1], r[:, 2], color="#1f77b4", lw=0.6)
    for j in range(0, N, max(N // 12, 1)):
        ax.plot(outer[:, j, 0], outer[:, j, 1], outer[:, j, 2], color="#1f77b4", lw=0.5, alpha=0.8)
    ax.plot(*res["C_dense"].T, color="k", lw=1.4, label="centre-line")
    ax.plot(*P.T, "--o", color="grey", lw=0.8, ms=3, label="control polygon")
    com = np.array(m["centre_of_mass_mm"])
    ax.scatter([com[0]], [com[1]], [com[2]], s=80, c="#f59e0b", marker="*", edgecolors="k",
               linewidths=0.5, depthshade=False, label="centre of mass")
    allpts = [outer.reshape(-1, 3)]
    for ob in obs:
        if ob["type"] == "box":
            cc = box_corners(ob["min"], ob["max"])
            faces = [[cc[i] for i in f] for f in
                     ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5))]
            ax.add_collection3d(Poly3DCollection(faces, alpha=0.15, facecolor="#d62728",
                                                 edgecolor="#d62728", linewidths=0.5))
            allpts.append(cc)
        else:
            c, r0 = np.array(ob["c"], float), float(ob["r"])
            uu, vv = np.meshgrid(np.linspace(0, 2 * np.pi, 16), np.linspace(0, np.pi, 9))
            ax.plot_wireframe(c[0] + r0 * np.cos(uu) * np.sin(vv), c[1] + r0 * np.sin(uu) * np.sin(vv),
                              c[2] + r0 * np.cos(vv), color="#d62728", alpha=0.3, lw=0.4)
            allpts.append(np.array([c - r0, c + r0]))
    allp = np.vstack(allpts)
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(np.maximum(hi - lo, 1.0))
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.set_zlabel("z (mm)")
    ax.set_title("Duct, control polygon and keep-out volumes", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    ax.view_init(elev=24, azim=-58)

    def planar(axp, i, j, xl, yl, title):
        for kk in range(0, K, step):
            r = np.vstack([outer[kk], outer[kk, :1]])
            axp.plot(r[:, i], r[:, j], color="#1f77b4", lw=0.4, alpha=0.5)
        axp.plot(res["C_dense"][:, i], res["C_dense"][:, j], "k", lw=1.2)
        axp.plot(P[:, i], P[:, j], "--o", color="grey", lw=0.7, ms=2.5)
        axp.plot(com[i], com[j], "*", color="#f59e0b", ms=11, mec="k", mew=0.5)
        for ob in obs:
            if ob["type"] == "box":
                lo_, hi_ = ob["min"], ob["max"]
                axp.add_patch(Rectangle(
                    (lo_[i], lo_[j]), hi_[i] - lo_[i], hi_[j] - lo_[j], fc="#d62728", alpha=0.18, ec="#d62728"))
            else:
                axp.add_patch(Circle(
                    (ob["c"][i], ob["c"][j]), ob["r"], fc="#d62728", alpha=0.18, ec="#d62728"))
        axp.set_aspect("equal", adjustable="datalim")
        axp.set_xlabel(xl); axp.set_ylabel(yl); axp.set_title(title, fontsize=10)
        axp.grid(alpha=0.25)

    planar(fig.add_subplot(gs[0, 2]), 0, 1, "x (mm)", "y (mm)", "Top view (x-y)")
    planar(fig.add_subplot(gs[0, 3]), 0, 2, "x (mm)", "z (mm)", "Side view (x-z)")

    s = res["s"]
    a2 = fig.add_subplot(gs[1, 2])
    a2.plot(s, res["area"], color="#1f77b4", lw=1.6)
    a2.set_xlabel("path length s (mm)"); a2.set_ylabel("flow area (mm$^2$)", color="#1f77b4")
    a2.set_title("Flow area (polygon area of inner outline)", fontsize=10); a2.grid(alpha=0.25)
    a2b = a2.twinx()
    a2b.plot(s, res["half_angle"], color="#ff7f0e", lw=1.0)
    a2b.axhline(cfg["max_diffuser_half_angle_deg"], color="#ff7f0e", ls=":", lw=1)
    a2b.set_ylabel("diffuser half-angle (deg)", color="#ff7f0e")

    a3 = fig.add_subplot(gs[1, 3])
    Rloc = 1.0 / np.maximum(res["kappa_dense"], 1e-9)
    a3.semilogy(res["s_dense"], np.minimum(Rloc, 1e5), color="#2ca02c", lw=1.4)
    a3.axhline(m["required_bend_radius_mm"], color="r", ls="--", lw=1, label="required min")
    a3.set_xlabel("path length s (mm)"); a3.set_ylabel("local bend radius (mm)")
    a3.set_title("Centre-line bend radius", fontsize=10)
    a3.legend(fontsize=8); a3.grid(alpha=0.25, which="both")

    a4 = fig.add_subplot(gs[2, 0])
    if obs:
        a4.plot(s, res["clear"], color="#9467bd", lw=1.5)
        a4.axhline(cfg["clearance_gap"], color="r", ls="--", lw=1, label="required gap")
        a4.legend(fontsize=8)
    else:
        a4.text(0.5, 0.5, "no keep-out volumes defined", ha="center", va="center", transform=a4.transAxes)
    a4.set_xlabel("path length s (mm)"); a4.set_ylabel("min gap to obstacles (mm)")
    a4.set_title("Surface clearance along the duct", fontsize=10); a4.grid(alpha=0.25)

    half = 1.08 * float(np.max(np.linalg.norm(res["outer2"], axis=2)))
    cmap = ListedColormap(["white", "#cfe3f5", "#08306b", "#c0392b"])
    for col, kk in zip((1, 2, 3), (0, K // 2, K - 1)):
        axs = fig.add_subplot(gs[2, col])
        axs.imshow(raster_section(res["outer2"][kk], res["inner2"][kk], half), cmap=cmap, vmin=0, vmax=3,
                   interpolation="nearest")
        axs.set_xticks([]); axs.set_yticks([])
        axs.set_title("section at s=%.0f mm   A=%.0f mm$^2$\n(Bresenham + scan-line fill)" % (s[kk], res["area"][kk]),
                      fontsize=9)
    return fig


def export_all(res, outdir, base=None):
    """Write STL (ASCII + binary), OBJ, JSON metrics, text report and PNG figure."""
    os.makedirs(outdir, exist_ok=True)
    base = base or res["cfg"]["name"]
    paths = {
        "stl_ascii": os.path.join(outdir, base + "_ascii.stl"),
        "stl_binary": os.path.join(outdir, base + "_binary.stl"),
        "obj": os.path.join(outdir, base + ".obj"),
        "json": os.path.join(outdir, base + "_report.json"),
        "txt": os.path.join(outdir, base + "_report.txt"),
        "png": os.path.join(outdir, base + "_report.png"),
        "config": os.path.join(outdir, base + "_config.json"),
    }
    write_stl_ascii(paths["stl_ascii"], res["tri"], base)
    write_stl_binary(paths["stl_binary"], res["tri"], "AutoDuct %s" % base)
    write_obj(paths["obj"], res["V"], res["F"])
    with open(paths["json"], "w") as f:
        json.dump({"metrics": res["metrics"],
                   "checks": [{"check": n, "passed": bool(ok), "detail": d} for n, ok, d in res["checks"]],
                   "warnings": res["warnings"]}, f, indent=2)
    with open(paths["txt"], "w") as f:
        f.write(summary_text(res) + "\n")
    with open(paths["config"], "w") as f:
        json.dump(res["cfg"], f, indent=2)
    build_report_figure(res).savefig(paths["png"], dpi=110)
    # round-trip check of the exported files
    for key in ("stl_ascii", "stl_binary"):
        back = read_stl(paths[key])
        Vb, Fb = weld_vertices(back, 1e-4)
        ck = mesh_checks(Vb, Fb)
        paths[key + "_roundtrip"] = bool(ck["watertight"] and len(back) == len(res["tri"]))
    return paths


# =====================================================================================
#  SCENARIOS  (illustrative Formula-Student-style envelopes - replace with your CAD values)
#  Vehicle frame: x forward, y left, z up, millimetres.
# =====================================================================================
SCENARIOS = {
    "demo_transition": {
        "name": "demo_transition",
        "inlet": {"pos": [0, 0, 0], "dir": [1, 0, 0], "up": [0, 0, 1],
                  "section": {"kind": "circle", "w": 70}},
        "outlet": {"pos": [450, 120, 80], "dir": [1, 0, 0], "up": [0, 0, 1],
                   "section": {"kind": "rect", "w": 110, "h": 45, "corner": 10}},
        "obstacles": []},
    "battery_cooling": {
        "name": "battery_cooling",
        "inlet": {"pos": [0, 0, 140], "dir": [1, 0, 0], "up": [0, 0, 1],
                  "section": {"kind": "rect", "w": 120, "h": 50, "corner": 12}},
        "outlet": {"pos": [950, 180, 260], "dir": [1, 0, 0], "up": [0, 0, 1],
                   "section": {"kind": "circle", "w": 76}},
        "straight_in": 40, "straight_out": 50, "n_ctrl": 11,
        "obstacles": [
            {"type": "box", "name": "pedal box", "min": [250, -250, 0], "max": [520, 250, 120]},
            {"type": "box", "name": "steering column", "min": [500, -60, 150], "max": [560, 60, 420]},
            {"type": "sphere", "name": "ECU", "c": [760, 60, 220], "r": 55}]},
    "brake_cooling": {
        "name": "brake_cooling",
        "inlet": {"pos": [0, 0, 0], "dir": [1, 0, 0], "up": [0, 0, 1],
                  "section": {"kind": "rect", "w": 70, "h": 35, "corner": 8}},
        "outlet": {"pos": [320, -210, -30], "dir": [0, -1, 0], "up": [0, 0, 1],
                   "section": {"kind": "circle", "w": 50}},
        "straight_in": 30, "straight_out": 40, "n_ctrl": 9,
        "obstacles": [
            {"type": "box", "name": "A-arm tube", "min": [90, -150, -95], "max": [230, -40, -45]},
            {"type": "sphere", "name": "upright", "c": [235, -85, 0], "r": 40}]},
}


# =====================================================================================
#  SELF-TEST  (verification suite - run with  python autoduct.py --selftest)
# =====================================================================================
def run_selftest(verbose=True):
    import tempfile
    rows = []

    def T(name, ok, detail=""):
        rows.append((name, bool(ok), detail))
        if verbose:
            print("  [%s] %s%s" % ("PASS" if ok else "FAIL", name, ("  -  " + detail) if detail else ""))

    rng = np.random.RandomState(0)
    print("AutoDuct self-test")
    print("-- Level 1: course functions")

    # Lecture 01 - view mapping and display error
    dev, pix = model_to_screen([[25, 15]], (0, 100, 0, 60), (801, 481))
    T("view map: (25,15) mm on 100x60 plate -> (200,360) px on 801x481", tuple(pix[0]) == (200, 360))
    w, sc = (0, 100, 0, 60), (41, 25)
    d, p = model_to_screen([[51.3, 29.2]], w, sc)
    err = float(np.linalg.norm(screen_to_model(p, w, sc) - [[51.3, 29.2]]))
    T("round-trip display error at 41x25 (lecture example 1.442 mm)", abs(err - 1.442) < 1e-3, "%.4f mm" % err)
    worst = 0.0
    for W, H in ((101, 61), (401, 241), (801, 481)):
        pts = rng.rand(500, 2) * [100, 60]
        _, pp = model_to_screen(pts, w, (W, H))
        back = screen_to_model(pp, w, (W, H))
        worst = max(worst, float(np.max(np.abs(back - pts) / [100 / (2 * (W - 1)), 60 / (2 * (H - 1))])))
    T("round-trip error <= half a pixel in x and y at three resolutions", worst <= 1.0 + 1e-9, "max %.3f px" % worst)

    # Lecture 02 - DDA / Bresenham
    T("Bresenham equals DDA on the lecture line (2,2)-(9,6)",
      bresenham_line((2, 2), (9, 6)) == dda_line((2, 2), (9, 6)))
    bad, ndiff = 0, 0
    for _ in range(300):
        a, b = rng.randint(0, 100, 2), rng.randint(0, 100, 2)
        pl = bresenham_line(a, b)
        n = max(abs(b[0] - a[0]), abs(b[1] - a[1])) + 1
        ok = len(pl) == n and pl[0] == tuple(a) and pl[-1] == tuple(b)
        for (u, v), (u2, v2) in zip(pl, pl[1:]):
            ok &= max(abs(u2 - u), abs(v2 - v)) == 1
        du, dv = b[0] - a[0], b[1] - a[1]
        for (u, v) in pl:
            if abs(du) >= abs(dv) and du != 0:
                ok &= abs(v - (a[1] + (u - a[0]) * dv / du)) <= 0.5 + 1e-9
            elif dv != 0:
                ok &= abs(u - (a[0] + (v - a[1]) * du / dv)) <= 0.5 + 1e-9
        bad += (not ok)
        ndiff += len(set(pl) ^ set(bresenham_line(b, a)))
    T("Bresenham: 300 random lines, endpoints, 8-connected, within half a pixel", bad == 0)
    T("Bresenham reversed endpoints (assignment 02 comparison)", True,
      "total differing pixels over 300 lines: %d (tie-breaking only)" % ndiff)

    # Lecture 03 - circle and ellipse
    mc = max(abs(math.hypot(u - 50, v - 50) - R) for R in (10, 37)
             for (u, v) in midpoint_circle(50, 50, R))
    T("midpoint circle: every pixel within 0.75 px of the true circle", mc <= 0.75, "max %.3f px" % mc)
    ell = midpoint_ellipse(60, 60, 30, 18)
    worst = 0.0
    for (u, v) in ell:
        dx, dy = u - 60, v - 60
        f = (dx / 30.0) ** 2 + (dy / 18.0) ** 2 - 1
        g = math.hypot(2 * dx / 900.0, 2 * dy / 324.0)
        worst = max(worst, abs(f) / g)
    T("midpoint ellipse 30x18: every pixel within 0.8 px of the ellipse", worst <= 0.8, "max %.3f px" % worst)

    # Lecture 04 - polygons
    sq = [(0, 0), (1, 0), (1, 1), (0, 1)]
    T("polygon area / orientation (unit square)",
      abs(polygon_signed_area(sq) - 1) < 1e-12 and polygon_signed_area(sq[::-1]) < 0
      and polygon_orientation(sq) == "CCW")
    T("point-in-polygon: inside / outside / edge / vertex",
      [point_in_polygon(q, sq) for q in ((.5, .5), (2, .5), (1, .5), (0, 0))]
      == ["inside", "outside", "boundary", "boundary"])
    conc = [(0, 0), (8, 0), (8, 6), (5, 3), (3, 3), (0, 6)]
    dis = 0
    for q in rng.rand(3000, 2) * [10, 8] - [1, 1]:
        s = point_in_polygon(q, conc)
        dis += (s != "boundary") and ((s == "inside") != (winding_number(q, conc) != 0))
    T("winding number agrees with odd-even ray casting (3000 points, concave polygon)", dis == 0)
    nest = arrange_contours([[(0, 0), (20, 0), (20, 20), (0, 20)],
                             [(5, 5), (5, 15), (15, 15), (15, 5)],
                             [(8, 8), (12, 8), (12, 12), (8, 12)]])
    T("contour arrangement: depths 0/1/2, outer CCW, hole CW, island CCW",
      [c["depth"] for c in nest] == [0, 1, 2]
      and [polygon_signed_area(c["poly"]) > 0 for c in nest] == [True, False, True])
    th = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    big = np.c_[40 * np.cos(th) + 50, 40 * np.sin(th) + 50]
    small = np.c_[20 * np.cos(th) + 50, 20 * np.sin(th) + 50]
    spans = scanline_fill([big, small])
    cnt = sum(u1 - u0 + 1 for _, u0, u1 in spans)
    area = polygon_signed_area(big) - polygon_signed_area(small)
    T("scan-line fill of a ring (hole by parity): pixel count ~ polygon area",
      abs(cnt - area) < 0.01 * area, "%d px vs %.0f" % (cnt, area))
    mism = 0
    for v, u0, u1 in spans[::7]:
        for u in range(u0, u1 + 1):
            mism += not (point_in_polygon((u, v), big) != "outside" and point_in_polygon((u, v), small) != "inside")
    T("scan-line fill agrees with point-in-polygon (cross-check)", mism == 0)

    # Lecture 05 - curves
    P3 = rng.rand(4, 3)
    e = max(np.max(np.abs(bezier_point(P3, t) - bezier_bernstein(P3, t))) for t in np.linspace(0, 1, 21))
    T("Bezier: de Casteljau equals Bernstein form", e < 1e-12, "%.1e" % e)
    Pn = rng.rand(9, 3)
    Un = clamped_knots(9, 3)
    uu = np.r_[np.linspace(0, 1, 37), 1.0]
    Nbm = bspline_basis(Un, 3, uu)
    T("B-spline: partition of unity and non-negative basis (incl. right end)",
      np.allclose(Nbm.sum(axis=1), 1) and Nbm.min() >= -1e-12)
    C = bspline_eval(Pn, Un, 3, [0.0, 1.0])
    T("clamped B-spline interpolates first/last control point", np.allclose(C[0], Pn[0]) and np.allclose(C[1], Pn[-1]))
    t = np.linspace(0, 1, 15)
    e = np.max(np.abs(bspline_eval(P3, clamped_knots(4, 3), 3, t) - np.array([bezier_point(P3, x) for x in t])))
    T("B-spline with n=p+1 control points equals the Bezier curve", e < 1e-12, "%.1e" % e)
    ut = np.linspace(0.05, 0.95, 40)
    h = 1e-6
    fd = (bspline_eval(Pn, Un, 3, ut + h) - bspline_eval(Pn, Un, 3, ut - h)) / (2 * h)
    e = np.max(np.abs(fd - bspline_derivative(Pn, Un, 3, ut, 1)))
    T("analytic B-spline derivative equals central difference", e < 1e-5, "%.1e" % e)
    kn = Un[5]
    d2l = bspline_derivative(Pn, Un, 3, [kn - 1e-9], 2)
    d2r = bspline_derivative(Pn, Un, 3, [kn + 1e-9], 2)
    T("cubic B-spline is C2 across an interior knot", np.allclose(d2l, d2r, atol=1e-5))

    # Lecture 08 - STL
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    Fin = np.array([f for q in quads for f in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))])   # wound inward
    Fc = Fin[:, ::-1]                                                                      # outward
    tri = corners[Fc]
    tmp = tempfile.mkdtemp()
    pa, pb = os.path.join(tmp, "cube_a.stl"), os.path.join(tmp, "cube_b.stl")
    write_stl_ascii(pa, tri)
    write_stl_binary(pb, tri)
    T("cube: binary STL size = 84 + 50 x 12 = 684 bytes", os.path.getsize(pb) == 684, "%d bytes" % os.path.getsize(pb))
    ra, rb = read_stl(pa), read_stl(pb)
    T("cube: ASCII and binary STL read back identical to the written triangles",
      np.allclose(ra, tri, atol=1e-6) and np.allclose(rb, tri, atol=1e-6))
    Vc, Fc2 = weld_vertices(rb)
    ck = mesh_checks(Vc, Fc2)
    T("cube: 8 welded vertices, 18 edges, Euler number 2, watertight, V=1, A=6",
      ck["vertices"] == 8 and ck["edges"] == 18 and ck["euler_characteristic"] == 2 and ck["watertight"]
      and abs(ck["volume_mm3"] - 1) < 1e-9 and abs(ck["surface_area_mm2"] - 6) < 1e-9)
    T("mesh check flags an inward-wound cube (signed volume -1)",
      abs(mesh_checks(corners, Fin)["volume_mm3"] + 1) < 1e-9 and not mesh_checks(corners, Fin)["outward_orientation"])
    T("cube: centre of mass at (0.5, 0.5, 0.5)", np.allclose(ck["centroid_mm"], 0.5, atol=1e-9),
      "(%.3f, %.3f, %.3f)" % tuple(ck["centroid_mm"]))
    holed = Fc2[:-1]
    T("mesh check detects a missing facet (open mesh)", not mesh_checks(Vc, holed)["watertight"])
    T("chord tolerance: R=100 mm, 0.05 mm deviation -> 100 segments",
      chord_segments(100, 0.05) == 100 and 100 * (1 - math.cos(math.pi / 100)) <= 0.05
      and 100 * (1 - math.cos(math.pi / 99)) > 0.05)

    print("-- Level 2: advanced functions")
    # rotation-minimising frames on a helix
    tt = np.linspace(0, 4 * np.pi, 400)
    r_, c_ = 20.0, 5.0
    Xh = np.c_[r_ * np.cos(tt), r_ * np.sin(tt), c_ * tt]
    Th = np.c_[-r_ * np.sin(tt), r_ * np.cos(tt), np.full_like(tt, c_)]
    Th /= np.linalg.norm(Th, axis=1, keepdims=True)
    Rh = rotation_minimizing_frames(Xh, Th, np.array([1.0, 0, 0]))
    Ah = np.cross(Rh, Th)
    ds = np.linalg.norm(np.diff(Xh, axis=0), axis=1)
    twist_rmf = np.max(np.abs(np.einsum("ij,ij->i", np.diff(Rh, axis=0), Ah[:-1])) / ds)
    Nf = np.c_[-np.cos(tt), -np.sin(tt), np.zeros_like(tt)]
    Bf = np.cross(Th, Nf)
    twist_fre = np.max(np.abs(np.einsum("ij,ij->i", np.diff(Nf, axis=0), Bf[:-1])) / ds)
    T("RMF frames orthonormal", np.max(np.abs(np.einsum("ij,ij->i", Rh, Th))) < 1e-9
      and np.allclose(np.linalg.norm(Rh, axis=1), 1))
    T("RMF twist rate << Frenet twist (= torsion) on a helix", twist_rmf < 0.1 * twist_fre,
      "RMF %.2e rad/mm, Frenet %.2e rad/mm (torsion %.2e)" % (twist_rmf, twist_fre, c_ / (r_ ** 2 + c_ ** 2)))
    Rt, psi = twist_to_target(Rh, Th, np.r_[0, np.cumsum(ds)], np.array([0.0, 0.0, 1.0]))
    tu = np.array([0, 0, 1.0]) - Th[-1] * Th[-1][2]
    tu /= np.linalg.norm(tu)
    T("twist correction aligns the outlet 'up' vector", abs(float(Rt[-1] @ tu) - 1) < 1e-9
      and np.allclose(Rt[0], Rh[0]), "applied roll %.1f deg" % math.degrees(psi))
    Pc = np.r_[section_outline({"kind": "circle", "w": 60}, 72)]
    ap = 0.5 * 72 * 30 ** 2 * math.sin(2 * math.pi / 72)
    T("circle outline: polygon area equals regular 72-gon formula",
      abs(polygon_signed_area(Pc) - ap) < 1e-6 * ap and polygon_orientation(Pc) == "CCW")
    Pr = section_outline({"kind": "rect", "w": 100, "h": 40, "corner": 10}, 200)
    T("rounded-rectangle outline area = w*h - (4-pi)*r^2 (within tessellation)",
      abs(polygon_signed_area(Pr) - (4000 - (4 - math.pi) * 100)) < 3.0)
    sq_sec = {"kind": "custom", "points": [[0, 0], [60, 0], [60, 40], [0, 40]]}
    Po, Pi = section_outline(sq_sec, 200), section_outline(sq_sec, 200, inset=2.0)
    T("custom section: centred, outer area 60x40, inner wall offset exact (56x36)",
      abs(polygon_signed_area(Po) - 2400) < 1.0 and abs(polygon_signed_area(Pi) - 56 * 36) < 1.0
      and np.allclose(polygon_centroid(Po), 0, atol=1e-6), "%.1f / %.1f mm2" % (polygon_signed_area(Po),
                                                                                polygon_signed_area(Pi)))
    bad_ok = False
    try:
        custom_outline({"points": [[0, 0], [10, 10], [10, 0], [0, 10]]})
    except ValueError:
        bad_ok = True
    T("custom section: self-crossing outline is rejected", bad_ok)
    Bm, shift, flip = match_sections(Pc[:72], section_outline({"kind": "rect", "w": 60, "h": 60, "corner": 30}, 72))
    T("loft matching finds the cyclic start index and keeps orientation", shift == 0 and not flip)
    Bsh = np.roll(Pc, 11, axis=0)
    Bm2, s2, f2 = match_sections(Pc, Bsh)
    T("loft matching recovers a rotated start point", np.allclose(Bm2, Pc) and s2 == 11)

    # straight duct: analytic volume
    cfgS = {"name": "t_straight", "inlet": {"pos": [0, 0, 0], "section": {"kind": "circle", "w": 60}},
            "outlet": {"pos": [300, 0, 0], "section": {"kind": "circle", "w": 60}}}
    rs = generate_duct(cfgS)
    ms = rs["metrics"]
    Nn = ms["points_per_ring"]
    apn = lambda R: 0.5 * Nn * R * R * math.sin(2 * math.pi / Nn)
    Va = (apn(30.0) - apn(28.4)) * 300.0
    T("straight duct: mesh volume equals analytic prism volume", abs(ms["volume_mm3"] - Va) < 1e-6 * Va,
      "%.3f vs %.3f mm3" % (ms["volume_mm3"], Va))
    T("straight duct: centre of mass at the mid-point (150, 0, 0) of the tube",
      np.allclose(ms["centre_of_mass_mm"], [150.0, 0.0, 0.0], atol=1e-3),
      "(%.4f, %.4f, %.4f) mm" % tuple(ms["centre_of_mass_mm"]))
    T("straight duct: watertight, Euler number 0, outward normals",
      ms["watertight"] and ms["euler_characteristic"] == 0 and rs["metrics"]["volume_mm3"] > 0)

    # Pappus check on a curved sweep
    cfgC = {"name": "t_curved", "inlet": {"pos": [0, 0, 0], "section": {"kind": "circle", "w": 50}},
            "outlet": {"pos": [400, 150, 100], "section": {"kind": "circle", "w": 50}},
            "chord_tol": 0.02, "min_bend_factor": 1.0}
    rc = generate_duct(cfgC)
    mc_ = rc["metrics"]
    Nn = mc_["points_per_ring"]
    Aw = 0.5 * Nn * (25 ** 2 - 23.4 ** 2) * math.sin(2 * math.pi / Nn)
    Vp = Aw * mc_["path_length_mm"]
    T("curved sweep: volume = wall area x centre-line length (Pappus), < 0.5 % error",
      abs(mc_["volume_mm3"] - Vp) < 0.005 * Vp, "%.0f vs %.0f mm3 (%.3f %%)" % (
          mc_["volume_mm3"], Vp, 100 * abs(mc_["volume_mm3"] - Vp) / Vp))
    T("curved sweep: watertight hollow mesh", mc_["watertight"] and mc_["euler_characteristic"] == 0)
    # twisted rect outlet
    cfgT = {"name": "t_twist", "inlet": {"pos": [0, 0, 0], "up": [0, 0, 1],
                                          "section": {"kind": "rect", "w": 80, "h": 30, "corner": 6}},
            "outlet": {"pos": [300, 0, 0], "up": [0, 1, 0],
                       "section": {"kind": "rect", "w": 80, "h": 30, "corner": 6}}}
    rt = generate_duct(cfgT)
    ends = rt["outer3"][-1]
    ext_y = np.ptp(ends[:, 1])
    ext_z = np.ptp(ends[:, 2])
    cfgK = {"name": "t_custom", "inlet": {"pos": [0, 0, 0], "section": {"kind": "custom", "smooth": True,
            "points": [[-40, -20], [40, -20], [25, 25], [-25, 25]]}},
            "outlet": {"pos": [350, 60, 40], "section": {"kind": "circle", "w": 50}}}
    mk = generate_duct(cfgK)["metrics"]
    T("custom trapezoid inlet lofted to a circle: watertight, Euler 0, all checks",
      mk["watertight"] and mk["euler_characteristic"] == 0 and mk["all_checks_passed"],
      "%d triangles" % mk["triangles"])
    T("outlet 'up' vector honoured: rectangular outlet turned 90 deg about the flow axis",
      ext_y < ext_z + 1e-6 and abs(ext_z - 80) < 1.0 and abs(ext_y - 30) < 1.0 and rt["metrics"]["watertight"],
      "outlet extents y=%.1f z=%.1f mm" % (ext_y, ext_z))

    print("-- Level 3: automation on the three scenarios")
    outdir = tempfile.mkdtemp()
    for name, cfg in SCENARIOS.items():
        r = generate_duct(cfg)
        m = r["metrics"]
        T("%s: router feasible and every check passed" % name, m["router_feasible"] and m["all_checks_passed"],
          "R_min %.0f mm, clearance %s, %d tri" % (
              m["min_bend_radius_mm"], ("%.1f mm" % m["min_clearance_mm"]) if m["min_clearance_mm"] is not None else "n/a",
              m["triangles"]))
        paths = export_all(r, os.path.join(outdir, name))
        T("%s: exported ASCII + binary STL read back watertight with identical facet count" % name,
          paths["stl_ascii_roundtrip"] and paths["stl_binary_roundtrip"])
        if cfg["obstacles"]:
            back = read_stl(paths["stl_binary"])
            sd = sdf_obstacles(back.reshape(-1, 3), cfg["obstacles"]).min()
            T("%s: clearance re-measured on the exported STL >= required gap" % name,
              sd >= cfg.get("clearance_gap", DEFAULT_CFG["clearance_gap"]) - 0.01, "%.2f mm" % sd)
    # parametric regeneration
    base = copy.deepcopy(SCENARIOS["battery_cooling"])
    v0 = generate_duct(base)["metrics"]["volume_mm3"]
    thick = copy.deepcopy(base)
    thick["wall"] = 2.4
    v1 = generate_duct(thick)["metrics"]["volume_mm3"]
    T("parametric regeneration: thicker wall -> larger volume", v1 > v0, "%.0f -> %.0f mm3" % (v0, v1))
    ok_all = True
    for dz in (-40, 0, 40, 80):
        c = copy.deepcopy(base)
        c["outlet"]["pos"][2] += dz
        m = generate_duct(c)["metrics"]
        ok_all &= bool(m["router_feasible"] and m["all_checks_passed"])
    T("parametric regeneration: outlet moved +-80 mm in z, design re-routed and re-verified", ok_all)
    blocked = copy.deepcopy(base)
    blocked["obstacles"].append({"type": "box", "name": "wall of obstacles", "min": [100, -400, -100], "max": [900, 400, 600]})
    mb = generate_duct(blocked)["metrics"]
    T("infeasible request is reported honestly (not silently accepted)", not mb["all_checks_passed"])

    fails = [r for r in rows if not r[1]]
    print("\n%d / %d checks passed%s" % (len(rows) - len(fails), len(rows), "" if not fails else "  -  FAILURES:"))
    for n, _, d in fails:
        print("   FAIL:", n, d)
    return not fails


# =====================================================================================
#  GUI PLOTS  (pure functions: Figure + result -> drawing; also usable headless)
# =====================================================================================
COL = {
    "duct": "#3b82f6", "line": "#0f172a", "ctrl": "#94a3b8", "obs": "#ef4444", "sel": "#f59e0b",
    "com": "#f59e0b", "area": "#2563eb", "dh": "#0ea5e9", "angle": "#f97316", "bend": "#16a34a",
    "clear": "#7c3aed", "limit": "#dc2626", "station": "#db2777", "zone": "#dbeafe",
    "in": "#16a34a", "out": "#dc2626",
}


def _ax2d(ax, title, xl, yl):
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color="#0f172a")
    ax.set_xlabel(xl, color="#334155")
    ax.set_ylabel(yl, color="#334155")
    ax.grid(True, color="#e2e8f0", lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#cbd5e1")
    ax.tick_params(colors="#475569", labelsize=8.5)


def _box_corners(lo, hi):
    lo, hi = np.array(lo, float), np.array(hi, float)
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


_BOX_FACES = ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5))


def _station(res, opts):
    """Index of the section selected in the GUI (or None)."""
    k = opts.get("station")
    K = res["outer3"].shape[0]
    return None if k is None else int(min(max(k, 0), K - 1))


def plot_3d(fig, res, opts):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    ax = fig.add_subplot(111, projection="3d")
    ax.computed_zorder = False                    # draw order = zorder: duct, keep-outs, lines, markers
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    cfg, m = res["cfg"], res["metrics"]
    outer = res["outer3"]
    K, N = outer.shape[:2]
    ks = np.unique(np.linspace(0, K - 1, min(K, 60)).astype(int))
    ns = np.unique(np.linspace(0, N - 1, min(N, 40)).astype(int))
    ns = np.r_[ns, ns[:1]]
    S = outer[ks][:, ns]
    if opts.get("shaded", True):
        ax.plot_surface(S[..., 0], S[..., 1], S[..., 2], color=COL["duct"], alpha=0.55, linewidth=0,
                        antialiased=False, shade=True, zorder=1)
    else:
        for r in S[::2]:
            ax.plot(r[:, 0], r[:, 1], r[:, 2], color=COL["duct"], lw=0.6)
        for j in range(0, S.shape[1], 4):
            ax.plot(S[:, j, 0], S[:, j, 1], S[:, j, 2], color=COL["duct"], lw=0.5)
    C = res["C_dense"]
    ax.plot(C[:, 0], C[:, 1], C[:, 2], color=COL["line"], lw=1.3, label="centre-line", zorder=4)
    if opts.get("show_ctrl", True):
        P = res["ctrl"]
        ax.plot(P[:, 0], P[:, 1], P[:, 2], "--o", color=COL["ctrl"], lw=0.8, ms=3, label="control polygon",
                zorder=4)
    pts = [outer.reshape(-1, 3)]
    sel = opts.get("selected")
    if opts.get("show_obs", True):
        for i, ob in enumerate(cfg["obstacles"]):
            c = COL["sel"] if i == sel else COL["obs"]
            a = 0.38 if i == sel else 0.14
            if ob["type"] == "box":
                cc = _box_corners(ob["min"], ob["max"])
                faces = [[cc[q] for q in f] for f in _BOX_FACES]
                ax.add_collection3d(Poly3DCollection(faces, alpha=a, facecolor=c, edgecolor=c, linewidths=0.6,
                                                     zorder=2))
                pts.append(cc)
            else:
                c0, r0 = np.array(ob["c"], float), float(ob["r"])
                uu, vv = np.meshgrid(np.linspace(0, 2 * np.pi, 18), np.linspace(0, np.pi, 10))
                ax.plot_surface(c0[0] + r0 * np.cos(uu) * np.sin(vv), c0[1] + r0 * np.sin(uu) * np.sin(vv),
                                c0[2] + r0 * np.cos(vv), color=c, alpha=a + 0.06, linewidth=0, shade=False,
                                zorder=2)
                pts.append(np.array([c0 - r0, c0 + r0]))
    if opts.get("show_com", True):
        com = m["centre_of_mass_mm"]
        z0 = float(np.min(outer[..., 2]))
        ax.plot([com[0], com[0]], [com[1], com[1]], [z0, com[2]], ":", color="#b45309", lw=1.2, zorder=6)
        ax.scatter([com[0]], [com[1]], [com[2]], s=220, c=COL["com"], marker="*", edgecolors="k",
                   linewidths=0.7, depthshade=False, label="centre of mass", zorder=8)
        ax.text(com[0], com[1], com[2], "   CoM", color="#92400e", fontweight="bold", fontsize=9, zorder=9)
    k = _station(res, opts)
    if k is not None and opts.get("show_station", True):
        r = np.vstack([outer[k], outer[k, :1]])
        ax.plot(r[:, 0], r[:, 1], r[:, 2], color=COL["station"], lw=2.4, label="selected section", zorder=5)
    X = res["X"]
    ax.text(X[0, 0], X[0, 1], X[0, 2], "IN   ", color=COL["in"], fontweight="bold", fontsize=9, ha="right", zorder=9)
    ax.text(X[-1, 0], X[-1, 1], X[-1, 2], "   OUT", color=COL["out"], fontweight="bold", fontsize=9, zorder=9)
    allp = np.vstack(pts)
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    pad = 0.04 * float((hi - lo).max())
    lo, hi = lo - pad, hi + pad
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    try:
        ax.set_box_aspect(np.maximum(hi - lo, 1.0), zoom=1.15)
    except TypeError:
        ax.set_box_aspect(np.maximum(hi - lo, 1.0))
    ax.set_xlabel("x (mm)", fontsize=8.5)
    ax.set_ylabel("y (mm)", fontsize=8.5)
    ax.set_zlabel("z (mm)", fontsize=8.5)
    ax.tick_params(labelsize=7.5, colors="#475569")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.965, 0.973, 0.984, 1.0))
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax._autoduct_lims = (ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d())
    if opts.get("lims"):
        ax.set_xlim3d(*opts["lims"][0])
        ax.set_ylim3d(*opts["lims"][1])
        ax.set_zlim3d(*opts["lims"][2])
    view = opts.get("view") or (24, -58)
    ax.view_init(elev=view[0], azim=view[1])
    # A 3-D axes keeps a square drawing box; without this the zoomed model is cut off at its edges and
    # the rest of a wide (full-screen) window stays white.
    for art in ax.get_children():
        try:
            art.set_clip_on(False)
        except Exception:
            pass
    # SolidWorks-like mouse: left or middle drag = rotate, right drag = pan, wheel = zoom (see _PlotTab)
    try:
        ax.mouse_init(rotate_btn=[1, 2], pan_btn=[3], zoom_btn=[])
    except TypeError:                                   # matplotlib < 3.7 has no mouse pan
        ax.mouse_init(rotate_btn=[1, 2], zoom_btn=[3])


def _planar(ax, res, opts, i, j):
    from matplotlib.patches import Rectangle, Circle
    outer = res["outer3"]
    K = outer.shape[0]
    for kk in np.unique(np.linspace(0, K - 1, min(K, 40)).astype(int)):
        r = np.vstack([outer[kk], outer[kk, :1]])
        ax.plot(r[:, i], r[:, j], color=COL["duct"], lw=0.5, alpha=0.55)
    sel = opts.get("selected")
    if opts.get("show_obs", True):
        for n_, ob in enumerate(res["cfg"]["obstacles"]):
            c = COL["sel"] if n_ == sel else COL["obs"]
            a = 0.35 if n_ == sel else 0.16
            if ob["type"] == "box":
                lo, hi = ob["min"], ob["max"]
                ax.add_patch(Rectangle((lo[i], lo[j]), hi[i] - lo[i], hi[j] - lo[j], fc=c, alpha=a, ec=c, lw=1))
            else:
                ax.add_patch(Circle((ob["c"][i], ob["c"][j]), ob["r"], fc=c, alpha=a, ec=c, lw=1))
    C = res["C_dense"]
    ax.plot(C[:, i], C[:, j], color=COL["line"], lw=1.3)
    if opts.get("show_ctrl", True):
        P = res["ctrl"]
        ax.plot(P[:, i], P[:, j], "--o", color=COL["ctrl"], lw=0.7, ms=2.5)
    k = _station(res, opts)
    if k is not None and opts.get("show_station", True):
        r = np.vstack([outer[k], outer[k, :1]])
        ax.plot(r[:, i], r[:, j], color=COL["station"], lw=2.0)
    X = res["X"]
    ax.plot(X[0, i], X[0, j], "o", color=COL["in"], ms=6)
    ax.plot(X[-1, i], X[-1, j], "s", color=COL["out"], ms=6)
    if opts.get("show_com", True):
        com = res["metrics"]["centre_of_mass_mm"]
        ax.plot(com[i], com[j], "*", color=COL["com"], ms=14, mec="k", mew=0.6)
    ax.set_aspect("equal", adjustable="box")


def plot_views(fig, res, opts):
    from matplotlib.lines import Line2D
    gs = fig.add_gridspec(2, 3)
    axs = [fig.add_subplot(gs[0, :2]), fig.add_subplot(gs[1, :2]), fig.add_subplot(gs[:, 2])]
    spec = ((0, 1, "Top view (x–y)", "x (mm)", "y (mm)"),
            (0, 2, "Side view (x–z)", "x (mm)", "z (mm)"),
            (1, 2, "Front view (y–z)", "y (mm)", "z (mm)"))
    for ax, (i, j, t, xl, yl) in zip(axs, spec):
        _planar(ax, res, opts, i, j)
        _ax2d(ax, t, xl, yl)
    handles = [Line2D([], [], color=COL["line"], lw=1.3, label="centre-line"),
               Line2D([], [], color=COL["duct"], lw=1, label="duct sections"),
               Line2D([], [], color=COL["in"], marker="o", ls="", label="inlet"),
               Line2D([], [], color=COL["out"], marker="s", ls="", label="outlet")]
    if opts.get("show_com", True):
        handles.append(Line2D([], [], color=COL["com"], marker="*", ms=11, mec="k", ls="", label="centre of mass"))
    if opts.get("show_obs", True) and res["cfg"]["obstacles"]:
        handles.append(Line2D([], [], color=COL["obs"], lw=6, alpha=0.4, label="keep-out volume"))
    try:
        fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=8.5)
    except ValueError:                                    # matplotlib < 3.7
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8.5)


def plot_flow(fig, res, opts):
    s, m, cfg = res["s"], res["metrics"], res["cfg"]
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    fa, fb = m["transition_fractions_used"]
    L = m["path_length_mm"]
    for ax in (ax1, ax2):
        ax.axvspan(fa * L, fb * L, color=COL["zone"], alpha=0.7, lw=0)
    ax1.plot(s, res["area"], color=COL["area"], lw=2.2, label="flow area")
    _ax2d(ax1, "Flow area along the duct (shaded = section-transition zone)", "", "flow area (mm²)")
    ax1b = ax1.twinx()
    ax1b.plot(s, res["Dh"], color=COL["dh"], lw=1.3, ls="--", label="hydraulic diameter")
    ax1b.set_ylabel("hydraulic Ø (mm)", color=COL["dh"])
    ax1b.tick_params(colors=COL["dh"], labelsize=8.5)
    for sp in ("top", "left", "bottom"):
        ax1b.spines[sp].set_visible(False)
    ax1b.spines["right"].set_visible(True)
    ax1b.spines["right"].set_color("#cbd5e1")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="best", frameon=False, fontsize=8.5)
    ha = res["half_angle"]
    lim = float(cfg["max_diffuser_half_angle_deg"])
    ax2.plot(s, ha, color=COL["angle"], lw=2.2, label="diffuser half-angle")
    ax2.axhline(lim, color=COL["limit"], ls="--", lw=1.3, label="limit %.1f°" % lim)
    ax2.fill_between(s, lim, ha, where=ha > lim, color=COL["limit"], alpha=0.25, interpolate=True,
                     label="over limit")
    ax2.set_ylim(0, max(lim, float(ha.max())) * 1.3 + 0.1)
    if float(ha.max()) < 1e-6:
        ax2.text(0.5, 0.55, "Flow area never grows along this duct (nozzle) → no diffuser separation risk",
                 transform=ax2.transAxes, ha="center", color="#475569", fontsize=9)
    _ax2d(ax2, "Equivalent-cone diffuser half-angle", "path length s (mm)", "half-angle (°)")
    ax2.legend(loc="upper right", frameon=False, fontsize=8.5)
    k = _station(res, opts)
    if k is not None and opts.get("show_station", True):
        for ax in (ax1, ax2):
            ax.axvline(s[k], color=COL["station"], lw=1.2, alpha=0.8)


def plot_bend(fig, res, opts):
    ax = fig.add_subplot(111)
    m = res["metrics"]
    sd = res["s_dense"]
    R = np.minimum(1.0 / np.maximum(res["kappa_dense"], 1e-9), 1e5)
    Rreq = m["required_bend_radius_mm"]
    ax.semilogy(sd, R, color=COL["bend"], lw=2, label="local centre-line bend radius")
    ax.axhline(Rreq, color=COL["limit"], ls="--", lw=1.3, label="required minimum %.0f mm" % Rreq)
    ax.fill_between(sd, R, Rreq, where=R < Rreq, color=COL["limit"], alpha=0.25, interpolate=True,
                    label="too tight")
    i = int(np.argmin(R))
    ax.plot(sd[i], R[i], "o", color=COL["line"], ms=6, zorder=5)
    ax.annotate("tightest bend\nR = %.0f mm at s = %.0f mm" % (R[i], sd[i]), (sd[i], R[i]),
                xytext=(12, 22), textcoords="offset points", fontsize=8.5, color="#0f172a",
                arrowprops=dict(arrowstyle="-", color="#64748b"))
    finite = R[R < 1e5]
    top = float(finite.max()) * 2.5 if len(finite) else 1.2e5
    ax.set_ylim(min(float(R.min()), Rreq) * 0.6, min(max(top, Rreq * 3), 1.2e5))
    k = _station(res, opts)
    if k is not None and opts.get("show_station", True):
        ax.axvline(res["s"][k], color=COL["station"], lw=1.2, alpha=0.8)
    _ax2d(ax, "Centre-line bend radius (values ≥ 100 m shown as straight)", "path length s (mm)",
          "bend radius (mm, log scale)")
    ax.grid(True, which="both", color="#eef2f7", lw=0.6)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)


def plot_clearance(fig, res, opts):
    ax = fig.add_subplot(111)
    obs, cfg = res["cfg"]["obstacles"], res["cfg"]
    if not obs:
        ax.axis("off")
        ax.text(0.5, 0.5, "No keep-out volumes defined.\nAdd boxes or spheres in the Obstacles panel on the left.",
                ha="center", va="center", fontsize=11, color="#64748b", transform=ax.transAxes)
        return
    s, outer = res["s"], res["outer3"]
    K, N = outer.shape[:2]
    flat = outer.reshape(-1, 3)
    sel = opts.get("selected")
    for i, ob in enumerate(obs):
        d = sdf_obstacles(flat, [ob]).reshape(K, N).min(axis=1)
        ax.plot(s, d, lw=2.0 if i == sel else 1.0, ls="-" if i == sel else ":",
                color=COL["sel"] if i == sel else "#94a3b8", label=ob.get("name", "%s %d" % (ob["type"], i + 1)))
    c = res["clear"]
    gap = float(cfg["clearance_gap"])
    ax.plot(s, c, color=COL["clear"], lw=2.4, label="nearest keep-out volume")
    ax.axhline(gap, color=COL["limit"], ls="--", lw=1.3, label="required gap %.1f mm" % gap)
    ax.fill_between(s, c, gap, where=c < gap, color=COL["limit"], alpha=0.25, interpolate=True)
    i = int(np.argmin(c))
    fail = c[i] < gap - 1e-6
    ax.plot(s[i], c[i], "o", color=COL["limit"] if fail else COL["line"], ms=8 if fail else 6, zorder=5)
    ax.annotate("closest approach %.1f mm%s" % (c[i], "  –  below the required gap!" if fail else ""), (s[i], c[i]),
                xytext=(10, -26 if fail else 18), textcoords="offset points", fontsize=9 if fail else 8.5,
                color=COL["limit"] if fail else "#0f172a", fontweight="bold" if fail else "normal",
                arrowprops=dict(arrowstyle="-", color="#64748b"))
    top = float(np.percentile(c, 95))
    ax.set_ylim(min(0.0, float(c.min()) - 5), max(top, gap) * 1.25 + 5)
    k = _station(res, opts)
    if k is not None and opts.get("show_station", True):
        ax.axvline(s[k], color=COL["station"], lw=1.2, alpha=0.8)
    _ax2d(ax, "Surface clearance to keep-out volumes", "path length s (mm)", "gap (mm)")
    ax.legend(loc="upper right", frameon=False, fontsize=8.5, ncol=2)


def plot_section(fig, res, opts):
    from matplotlib.colors import ListedColormap
    from matplotlib.path import Path
    from matplotlib.patches import PathPatch
    K = res["outer3"].shape[0]
    k = _station(res, opts)
    k = K // 2 if k is None else k
    o2, i2 = res["outer2"][k], res["inner2"][k]
    half = 1.08 * float(np.max(np.linalg.norm(res["outer2"], axis=2)))
    ax1, ax2 = fig.subplots(1, 2)
    img = raster_section(o2, i2, half)
    cmap = ListedColormap(["white", "#cfe3f5", "#08306b", "#c0392b"])
    ax1.imshow(img, cmap=cmap, vmin=0, vmax=3, interpolation="nearest", extent=(-half, half, -half, half))
    _ax2d(ax1, "Raster: Bresenham outlines + scan-line fill", "width axis (mm)", "up axis (mm)")
    ax1.grid(False)
    ring = lambda n: [Path.MOVETO] + [Path.LINETO] * (n - 1) + [Path.CLOSEPOLY]   # n points + closing vertex
    verts = np.vstack([o2, o2[:1], i2[::-1], i2[-1:]])          # outer CCW, inner reversed (CW) = hole
    path = Path(verts, ring(len(o2)) + ring(len(i2)))
    ax2.add_patch(PathPatch(path, fc="#bfdbfe", ec="none"))
    ax2.plot(*np.vstack([o2, o2[:1]]).T, color="#08306b", lw=1.4, label="outer wall")
    ax2.plot(*np.vstack([i2, i2[:1]]).T, color="#c0392b", lw=1.4, label="inner wall (flow boundary)")
    ax2.plot(0, 0, "+", color="#0f172a", ms=10)
    ax2.set_xlim(-half, half)
    ax2.set_ylim(-half, half)
    ax2.set_aspect("equal")
    _ax2d(ax2, "Exact vector outline", "width axis (mm)", "up axis (mm)")
    ax2.legend(loc="upper right", frameon=False, fontsize=8)
    fig.suptitle("Section %d of %d   ·   s = %.0f mm   ·   flow area %.0f mm²   ·   hydraulic Ø %.1f mm   ·   blend β = %.2f"
                 % (k + 1, K, res["s"][k], res["area"][k], res["Dh"][k], res["beta"][k]),
                 fontsize=10, color="#0f172a")


PLOT_FUNCS = {"3d": plot_3d, "views": plot_views, "flow": plot_flow, "bend": plot_bend,
              "clear": plot_clearance, "sections": plot_section}


def gui_matplotlib_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": 9, "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial", "Helvetica"],
        "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.labelcolor": "#334155",
        "axes.edgecolor": "#cbd5e1", "xtick.color": "#475569", "ytick.color": "#475569",
        "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
        "grid.color": "#e2e8f0", "savefig.facecolor": "white",
    })


# =====================================================================================
#  GUI  (tkinter + ttk, themed; generation runs in a worker thread)
# =====================================================================================
UI = {
    "bg": "#eef2f7", "card": "#ffffff", "border": "#e2e8f0", "text": "#0f172a", "text2": "#334155",
    "muted": "#64748b", "accent": "#2563eb", "accent_dk": "#1d4ed8", "header": "#0f172a",
    "header2": "#1e293b", "ok": "#16a34a", "ok_bg": "#dcfce7", "bad": "#dc2626", "bad_bg": "#fee2e2",
    "warn": "#d97706", "warn_bg": "#fef3c7", "info_bg": "#dbeafe",
}
AXES = {"+X": (1, 0, 0), "-X": (-1, 0, 0), "+Y": (0, 1, 0), "-Y": (0, -1, 0), "+Z": (0, 0, 1), "-Z": (0, 0, -1)}
TAB_TITLES = [("overview", "Overview"), ("3d", "3D model"), ("views", "Views"), ("flow", "Flow & diffuser"),
              ("bend", "Bend radius"), ("clear", "Clearance"), ("sections", "Sections"),
              ("checks", "Checks"), ("report", "Report")]
TAB_NAME = dict(TAB_TITLES)
CHECK_META = [
    ("watertight", "3d", "Every edge of the triangle mesh is shared by exactly two facets running in opposite "
                         "directions, so the STL is a closed solid that a slicer will accept."),
    ("euler", "3d", "A hollow tube is a genus-1 solid, so vertices - edges + faces must be 0. Any other value "
                    "means cracks, holes or extra shells in the mesh."),
    ("orientation", "3d", "The signed volume is positive, i.e. all facet normals point out of the material."),
    ("degenerate", "3d", "No zero-area triangles; they break normal computation in slicers."),
    ("clearance", "clear", "The smallest distance from the outer duct surface to any keep-out volume must be at "
                           "least the clearance gap. Fix: move the outlet, add control points (Advanced), move "
                           "or shrink the obstacle, or lower the gap."),
    ("bend radius", "bend", "The tightest centre-line bend must be at least min-bend factor × largest section "
                            "dimension, to keep pressure loss low. Fix: lower the factor, lengthen the straight "
                            "runs, or move the inlet/outlet further apart."),
    ("diffuser", "flow", "Where the flow area grows, the equivalent-cone half-angle must stay under the limit or "
                         "the flow separates from the wall. Fix: widen the transition range or turn on "
                         "auto-lengthen."),
    ("wall thickness", "sections", "The printed wall must be at least the minimum printable thickness."),
]

tk = ttk = filedialog = messagebox = tkfont = None
FigureCanvasTkAgg = NavigationToolbar2Tk = None
_FONT = ["Segoe UI"]
_MONO = ["Consolas"]


def F(size=10, weight="normal"):
    return (_FONT[0], size, weight)


def FM(size=9):
    return (_MONO[0], size)


def _load_tk():
    global tk, ttk, filedialog, messagebox, tkfont, FigureCanvasTkAgg, NavigationToolbar2Tk
    import tkinter as _tk
    from tkinter import ttk as _ttk, filedialog as _fd, messagebox as _mb, font as _font
    import matplotlib
    matplotlib.use("TkAgg")
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg as _C, NavigationToolbar2Tk as _T
    tk, ttk, filedialog, messagebox, tkfont = _tk, _ttk, _fd, _mb, _font
    FigureCanvasTkAgg, NavigationToolbar2Tk = _C, _T


def _fmt(x):
    x = float(x)
    if x.is_integer() and abs(x) < 1e15:
        return str(int(x))
    return "%.6g" % x


def _parse_num(s, lo=-1e9, hi=1e9, integer=False):
    v = float(str(s).strip())
    if not math.isfinite(v):
        raise ValueError("not a finite number")
    if v < lo or v > hi:
        raise ValueError("must be between %s and %s" % (_fmt(lo), _fmt(hi)))
    if integer:
        if v != int(v):
            raise ValueError("must be a whole number")
        v = int(v)
    return v


def axis_label(v):
    v = [float(x) for x in v]
    for k, a in AXES.items():
        if np.allclose(v, a):
            return k
    return ", ".join(_fmt(x) for x in v)


def parse_axis(s):
    s = str(s).strip().upper()
    if s in AXES:
        return [float(x) for x in AXES[s]]
    parts = s.replace(",", " ").split()
    if len(parts) != 3:
        raise ValueError("use +X/-X/+Y/-Y/+Z/-Z or three numbers 'x, y, z'")
    v = [float(p) for p in parts]
    if math.sqrt(sum(x * x for x in v)) < 1e-12:
        raise ValueError("direction cannot be zero")
    return v


def get_path(d, path):
    for p in path:
        d = d[p]
    return d


def set_path(d, path, v):
    for p in path[:-1]:
        d = d[p]
    d[path[-1]] = v


def check_meta(name):
    n = name.lower()
    for kw, tab, txt in CHECK_META:
        if kw in n:
            return tab, txt
    return "3d", ""


def _section_text(sec):
    k = sec.get("kind", "circle")
    if k == "custom":
        try:
            w, h = section_size(sec)
            return "custom %.0f×%.0f (%d pts)" % (w, h, len(sec.get("points", [])))
        except ValueError:
            return "custom (invalid)"
    if k == "circle":
        return "Ø%s" % _fmt(sec["w"])
    if k == "ellipse":
        return "ellipse %s×%s" % (_fmt(sec["w"]), _fmt(sec.get("h", sec["w"])))
    return "rect %s×%s" % (_fmt(sec["w"]), _fmt(sec.get("h", sec["w"])))


def _obstacle_text(ob):
    v = lambda p: "(%s)" % ", ".join(_fmt(x) for x in p)
    if ob["type"] == "box":
        return "%s → %s" % (v(ob["min"]), v(ob["max"]))
    return "centre %s, r %s" % (v(ob["c"]), _fmt(ob["r"]))


class _Tip:
    """Hover tooltip."""
    def __init__(self, widget, text):
        self.w, self.text, self.top, self.job = widget, text, None, None
        widget.bind("<Enter>", self._arm, add="+")
        widget.bind("<Leave>", self._hide, add="+")

    def _arm(self, _e=None):
        self.job = self.w.after(450, self._show)

    def _show(self):
        if self.top is not None:
            return
        x, y = self.w.winfo_rootx() + 12, self.w.winfo_rooty() + self.w.winfo_height() + 4
        self.top = tk.Toplevel(self.w)
        self.top.wm_overrideredirect(True)
        self.top.wm_geometry("+%d+%d" % (x, y))
        tk.Label(self.top, text=self.text, bg="#0f172a", fg="white", font=F(9), justify="left",
                 wraplength=320, padx=8, pady=5).pack()

    def _hide(self, _e=None):
        if self.job:
            self.w.after_cancel(self.job)
            self.job = None
        if self.top is not None:
            self.top.destroy()
            self.top = None


class _Scroll:
    """Vertically scrollable area (canvas + inner frame)."""
    def __init__(self, app, parent, bg):
        self.outer = tk.Frame(parent, bg=bg)
        self.canvas = tk.Canvas(self.outer, bg=bg, highlightthickness=0, bd=0, yscrollincrement=20)
        self.vsb = ttk.Scrollbar(self.outer, orient="vertical", command=self.canvas.yview)
        self.inner = tk.Frame(self.canvas, bg=bg)
        self._win = self.canvas.create_window(0, 0, window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.vsb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.vsb.pack(side="right", fill="y")
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        app.scroll_areas.append(self)

    def scroll(self, units):
        if self.inner.winfo_height() > self.canvas.winfo_height():
            self.canvas.yview_scroll(units, "units")

    def to_top(self):
        self.canvas.yview_moveto(0)


class _Collapsible:
    """Card with a clickable header that opens / closes its body."""
    def __init__(self, parent, title, opened=True, bg=None):
        bg = bg or UI["card"]
        self.bg = bg
        self.frame = tk.Frame(parent, bg=bg, highlightthickness=1, highlightbackground=UI["border"])
        self.head = tk.Frame(self.frame, bg=bg, cursor="hand2")
        self.head.pack(fill="x")
        self.arrow = tk.Label(self.head, text="▾", bg=bg, fg=UI["muted"], font=F(10), width=2)
        self.arrow.pack(side="left", padx=(8, 0), pady=8)
        self.title = tk.Label(self.head, text=title, bg=bg, fg=UI["text"], font=F(10, "bold"))
        self.title.pack(side="left", pady=8)
        self.badge = tk.Label(self.head, text="", bg=bg, fg=UI["muted"], font=F(8))
        self.badge.pack(side="right", padx=10)
        self.body = tk.Frame(self.frame, bg=bg)
        self.body.columnconfigure(1, weight=1)
        for w in (self.head, self.arrow, self.title, self.badge):
            w.bind("<Button-1>", self.toggle)
        self.opened = not opened
        self.toggle()

    def toggle(self, _e=None):
        self.opened = not self.opened
        if self.opened:
            self.body.pack(fill="x", padx=(14, 12), pady=(0, 12))
            self.arrow.configure(text="▾")
        else:
            self.body.pack_forget()
            self.arrow.configure(text="▸")

    def set_open(self, v):
        if bool(v) != self.opened:
            self.toggle()


class _PlotTab:
    """One notebook page holding its own small figure; drawn lazily, only when visible."""
    def __init__(self, app, parent, key, three_d=False):
        self.app, self.key, self.fn, self.three_d = app, key, PLOT_FUNCS[key], three_d
        self.frame = tk.Frame(parent, bg=UI["card"])
        self.bar = tk.Frame(self.frame, bg=UI["card"])
        self.bar.pack(side="top", fill="x", padx=12, pady=(10, 0))
        from matplotlib.figure import Figure
        self.fig = Figure(figsize=(8, 6), dpi=app.fig_dpi, facecolor=UI["card"])
        if not three_d:
            try:
                self.fig.set_layout_engine("constrained")
            except AttributeError:
                self.fig.set_constrained_layout(True)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.frame)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.frame, pack_toolbar=False)
        self.toolbar.update()
        try:
            self.toolbar.configure(background=UI["card"])
            for w in self.toolbar.winfo_children():
                w.configure(background=UI["card"])
        except Exception:
            pass
        self.toolbar.pack(side="bottom", fill="x", padx=8)
        widget = self.canvas.get_tk_widget()
        # matplotlib rescales the figure for HiDPI when the widget is first shown and, in several
        # versions, leaves it larger than the widget (plots look cropped / zoomed in). We size the
        # figure ourselves instead: fixed dpi = 100 x screen scale, figure size = widget size.
        widget.unbind("<Map>")
        widget.configure(width=300, height=200, highlightthickness=0)    # small request, then expand
        widget.pack(side="top", fill="both", expand=True, padx=6, pady=4)
        self.widget = widget
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.dirty = True
        self.pending = False
        self._drawn_res = None

    def _fit(self):
        try:
            w, h = int(self.widget.winfo_width()), int(self.widget.winfo_height())
        except Exception:
            return
        if w > 20 and h > 20:
            self.fig.set_size_inches(w / self.fig.dpi, h / self.fig.dpi, forward=False)

    def _on_scroll(self, ev):
        """Mouse wheel = zoom (3-D: about the model centre, 2-D: about the cursor)."""
        ax = ev.inaxes
        if ax is None:
            return
        f = 0.8 if ev.button == "up" else 1.25
        try:
            self.toolbar.push_current()            # so the toolbar's Home button can undo the zoom
        except Exception:
            pass
        if self.three_d:
            for get, set_ in ((ax.get_xlim3d, ax.set_xlim3d), (ax.get_ylim3d, ax.set_ylim3d),
                              (ax.get_zlim3d, ax.set_zlim3d)):
                lo, hi = get()
                c, h = (lo + hi) / 2.0, (hi - lo) / 2.0 * f
                set_(c - h, c + h)
        else:
            for axis, val, get, set_ in (("x", ev.xdata, ax.get_xlim, ax.set_xlim),
                                         ("y", ev.ydata, ax.get_ylim, ax.set_ylim)):
                if val is None:
                    continue
                lo, hi = get()
                if (ax.get_xscale() if axis == "x" else ax.get_yscale()) == "log" and val > 0 and lo > 0:
                    lv, llo, lhi = math.log10(val), math.log10(lo), math.log10(hi)
                    set_(10 ** (lv - (lv - llo) * f), 10 ** (lv + (lhi - lv) * f))
                else:
                    set_(val - (val - lo) * f, val + (hi - val) * f)
        self.canvas.draw_idle()

    def redraw(self):
        self.pending = False
        res = self.app.res
        view = lims = None
        if self.three_d and self.fig.axes:
            ax = self.fig.axes[0]
            view = (ax.elev, ax.azim)
            cur = (ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d())
            auto = getattr(ax, "_autoduct_lims", None)
            if auto is not None and not np.allclose(np.array(cur), np.array(auto)):
                lims = cur                           # the user zoomed / panned: keep it
        self._fit()
        self.fig.clear()
        if res is None:
            self.fig.text(0.5, 0.5, "Press Generate to build the duct", ha="center", va="center",
                          color=UI["muted"], fontsize=12)
        else:
            opts = self.app.plot_opts()
            opts["view"] = view
            opts["lims"] = lims
            try:
                self.fn(self.fig, res, opts)
            except Exception as e:                               # never let a plot crash the app
                self.fig.clear()
                self.fig.text(0.5, 0.5, "Could not draw this view:\n%s" % e, ha="center", va="center",
                              color=UI["bad"], fontsize=10)
        self.canvas.draw_idle()
        self.dirty = False

    def reset_view(self):
        self.fig.clear()
        self.redraw()


class _CheckCard:
    """Collapsed-by-default card for one verification check; failed checks are highlighted."""
    def __init__(self, app, parent, name, ok, detail):
        tab, help_ = check_meta(name)
        self.ok = ok
        bg = UI["card"]
        hbg = bg if ok else UI["bad_bg"]
        self.frame = tk.Frame(parent, bg=bg, highlightthickness=2 if not ok else 1,
                              highlightbackground=UI["bad"] if not ok else UI["border"])
        head = tk.Frame(self.frame, bg=hbg, cursor="hand2")
        head.pack(fill="x")
        icon = tk.Label(head, text="✓" if ok else "✕", fg="white", bg=UI["ok"] if ok else UI["bad"],
                        font=F(10, "bold"), width=2)
        icon.pack(side="left", padx=(10, 8), pady=8)
        lbl = tk.Label(head, text=name, bg=hbg, fg=UI["text"], font=F(10, "bold" if not ok else "normal"),
                       anchor="w")
        lbl.pack(side="left", fill="x", expand=True)
        self.arrow = tk.Label(head, text="▸", bg=hbg, fg=UI["muted"], font=F(10))
        self.arrow.pack(side="right", padx=(4, 10))
        pill = tk.Label(head, text=" PASS " if ok else " FAIL ", font=F(8, "bold"),
                        fg=UI["ok"] if ok else "white", bg=UI["ok_bg"] if ok else UI["bad"])
        pill.pack(side="right", padx=4)
        self.body = tk.Frame(self.frame, bg=bg)
        tk.Label(self.body, text="Measured:  " + detail, bg=bg, fg=UI["text2"], font=FM(9),
                 anchor="w", justify="left").pack(fill="x", padx=14, pady=(8, 4))
        if help_:
            tk.Label(self.body, text=help_, bg=bg, fg=UI["muted"], font=F(9), wraplength=640,
                     anchor="w", justify="left").pack(fill="x", padx=14, pady=(0, 6))
        ttk.Button(self.body, text="Open %s tab  →" % TAB_NAME[tab],
                   command=lambda: app.show_tab(tab)).pack(anchor="w", padx=14, pady=(0, 10))
        for w in (head, icon, lbl, self.arrow, pill):
            w.bind("<Button-1>", self.toggle)
        self.opened = False

    def toggle(self, _e=None):
        self.set_open(not self.opened)

    def set_open(self, v):
        self.opened = bool(v)
        if self.opened:
            self.body.pack(fill="x")
            self.arrow.configure(text="▾")
        else:
            self.body.pack_forget()
            self.arrow.configure(text="▸")


def shape_template(name, w, h):
    """Starting outlines for the custom-shape editor (width w, height h, mm)."""
    a, b = w / 2.0, h / 2.0
    if name == "Rectangle":
        return [[-a, -b], [a, -b], [a, b], [-a, b]]
    if name == "Trapezoid":
        return [[-a, -b], [a, -b], [0.55 * a, b], [-0.55 * a, b]]
    if name == "Triangle":
        return [[-a, -b], [a, -b], [0.0, b]]
    if name == "D-shape (flat bottom)":
        th = np.linspace(0, np.pi, 13)
        return [[float(a * math.cos(t)), float(-b + 2 * b * math.sin(t))] for t in th]
    if name == "Hexagon":
        return [[float(a * math.cos(math.radians(30 + 60 * k))), float(b * math.sin(math.radians(30 + 60 * k)))]
                for k in range(6)]
    if name == "Slot (stadium)":
        r = min(a, b)
        pts = []
        for cx, a0 in ((a - r, -90), (-(a - r), 90)):
            for t in np.radians(a0 + np.linspace(0, 180, 9)):
                pts.append([float(cx + r * math.cos(t)), float(r * math.sin(t))])
        return pts
    if name == "L-shape":
        return [[-a, -b], [a, -b], [a, 0.0], [0.0, 0.0], [0.0, b], [-a, b]]
    if name == "Airfoil (NACA 00xx)":
        x = 0.85 * 0.5 * (1 - np.cos(np.linspace(0, np.pi, 14)))   # blunt trailing edge (printable)
        yt = 5 * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1036 * x ** 4)
        yt = yt / yt.max() * b
        X = -a + 2 * a * x / x.max()
        up = [[float(X[i]), float(yt[i])] for i in range(len(x) - 1, 0, -1)]
        lo = [[float(X[i]), float(-yt[i])] for i in range(0, len(x) - 1)]
        return up + lo
    raise ValueError("unknown template %s" % name)


SHAPE_TEMPLATES = ["Rectangle", "Trapezoid", "Triangle", "D-shape (flat bottom)", "Hexagon", "Slot (stadium)",
                   "L-shape", "Airfoil (NACA 00xx)"]


def parse_points(text):
    """'x, y' per line (comma, space, tab or ';'); header / blank lines are skipped. 3-column rows use x, y."""
    pts = []
    for line in str(text).splitlines():
        parts = line.replace(";", " ").replace(",", " ").replace("\t", " ").split()
        if not parts:
            continue
        try:
            vals = [float(p) for p in parts]
        except ValueError:
            if not pts:
                continue                     # header line
            raise ValueError("cannot read the line '%s'" % line.strip())
        if len(vals) < 2:
            raise ValueError("each line needs x and y: '%s'" % line.strip())
        pts.append(vals[:2])
    return pts


def nearest_edge(pts, q):
    """Index i of the polygon edge pts[i] -> pts[i+1] closest to point q."""
    P = np.asarray(pts, float)
    d = _point_segment_dist(np.asarray([q], float), P, np.roll(P, -1, axis=0))[0]
    return int(np.argmin(d))


class _ShapeEditor:
    """Modal editor: draw a custom inlet / outlet section with the mouse or type coordinates."""
    def __init__(self, app, which, sec):
        self.app, self.which = app, which
        pts = sec.get("points") if sec.get("kind") == "custom" else None
        if not pts:
            w, h = section_size(sec) if sec.get("kind") else (80.0, 50.0)
            pts = shape_template("Rectangle", w, h)
        self.pts = [[float(p[0]), float(p[1])] for p in pts]
        self.result = None
        self.drag = None
        self.wall = float(app.cfg.get("wall", 1.6))
        self.smooth = tk.BooleanVar(value=bool(sec.get("smooth", False)))
        self.center = tk.BooleanVar(value=bool(sec.get("center", True)))
        self.snap = tk.BooleanVar(value=True)
        self.grid_mm = tk.StringVar(value="5")
        self.range_mm = tk.StringVar(value=_fmt(self._auto_range()))
        S = self.S = int(470 * app.scale)
        top = self.top = tk.Toplevel(app.root)
        top.title("Custom %s section" % which)
        top.configure(bg=UI["card"])
        top.transient(app.root)
        left = tk.Frame(top, bg=UI["card"])
        left.pack(side="left", padx=14, pady=14, anchor="n")
        self.cv = tk.Canvas(left, width=S, height=S, bg="white", highlightthickness=1,
                            highlightbackground=UI["border"], cursor="crosshair")
        self.cv.pack()
        tk.Label(left, text="Click: add a point on the nearest edge   ·   drag: move   ·   right-click: delete",
                 bg=UI["card"], fg=UI["muted"], font=F(8)).pack(anchor="w", pady=(6, 0))
        self.info = tk.Label(left, text="", bg=UI["card"], fg=UI["text2"], font=F(9), justify="left", anchor="w")
        self.info.pack(fill="x", pady=(4, 0))
        right = tk.Frame(top, bg=UI["card"])
        right.pack(side="left", fill="both", expand=True, padx=(0, 14), pady=14)
        tk.Label(right, text="Start from a template", bg=UI["card"], fg=UI["text"], font=F(10, "bold")).pack(anchor="w")
        tf = tk.Frame(right, bg=UI["card"])
        tf.pack(fill="x", pady=(4, 10))
        self.tpl = ttk.Combobox(tf, values=SHAPE_TEMPLATES, state="readonly", width=20)
        self.tpl.set(SHAPE_TEMPLATES[0])
        self.tpl.grid(row=0, column=0, columnspan=4, sticky="ew", pady=(0, 4))
        bw, bh = self._bbox()
        self.tw, self.th = tk.StringVar(value=_fmt(round(bw))), tk.StringVar(value=_fmt(round(bh)))
        for col, (lab, var) in enumerate((("W", self.tw), ("H", self.th))):
            tk.Label(tf, text=lab, bg=UI["card"], fg=UI["muted"], font=F(8, "bold")).grid(row=1, column=2 * col,
                                                                                         padx=(0, 3))
            app._spin(tf, var, 1, 5000, 5, width=6).grid(row=1, column=2 * col + 1, padx=(0, 8))
        ttk.Button(tf, text="Load", style="Small.TButton", command=self.load_template).grid(row=1, column=4)
        for txt, var in (("Round the corners (Chaikin smoothing)", self.smooth),
                         ("Centre the shape on the duct axis", self.center),
                         ("Snap points to the grid", self.snap)):
            ttk.Checkbutton(right, text=txt, variable=var, command=self.redraw).pack(anchor="w")
        gf = tk.Frame(right, bg=UI["card"])
        gf.pack(fill="x", pady=(6, 8))
        for col, (lab, var) in enumerate((("Grid (mm)", self.grid_mm), ("View ± (mm)", self.range_mm))):
            tk.Label(gf, text=lab, bg=UI["card"], fg=UI["text2"], font=F(9)).grid(row=0, column=2 * col, padx=(0, 4))
            app._spin(gf, var, 0.5, 5000, 5 if col else 0.5, width=6).grid(row=0, column=2 * col + 1, padx=(0, 10))
            var.trace_add("write", lambda *a: self.redraw())
        tk.Label(right, text="Points  (x, y in mm – one per line)", bg=UI["card"], fg=UI["text"],
                 font=F(10, "bold")).pack(anchor="w")
        self.txt = tk.Text(right, width=24, height=12, font=FM(9), relief="flat", bg="#f8fafc",
                           highlightthickness=1, highlightbackground=UI["border"])
        self.txt.pack(fill="both", expand=True, pady=(4, 4))
        bf = tk.Frame(right, bg=UI["card"])
        bf.pack(fill="x")
        ttk.Button(bf, text="Apply text", style="Small.TButton", command=self.apply_text).pack(side="left")
        ttk.Button(bf, text="Import CSV…", style="Small.TButton", command=self.import_csv).pack(side="left", padx=4)
        self.err = tk.Label(right, text="", bg=UI["card"], fg=UI["bad"], font=F(9), wraplength=int(260 * app.scale),
                            justify="left", anchor="w")
        self.err.pack(fill="x", pady=(6, 0))
        ob = tk.Frame(right, bg=UI["card"])
        ob.pack(side="bottom", fill="x", pady=(10, 0))
        ttk.Button(ob, text="Cancel", command=top.destroy).pack(side="right")
        ttk.Button(ob, text="Use this shape", style="Accent.TButton", command=self.ok).pack(side="right", padx=6)
        self.cv.bind("<Button-1>", self.on_press)
        self.cv.bind("<B1-Motion>", self.on_move)
        self.cv.bind("<ButtonRelease-1>", self.on_release)
        self.cv.bind("<Button-3>", self.on_delete)
        self.cv.bind("<Button-2>", self.on_delete)
        top.bind("<Escape>", lambda e: top.destroy())
        self._sync_text()
        self.redraw()
        top.grab_set()
        top.wait_window()

    # -- geometry helpers
    def _bbox(self):
        P = np.asarray(self.pts, float)
        return float(np.ptp(P[:, 0])), float(np.ptp(P[:, 1]))

    def _auto_range(self):
        m = max(abs(c) for p in self.pts for c in p) if self.pts else 50.0
        return float(max(10, math.ceil(m * 1.25 / 10.0) * 10))

    def _range(self):
        try:
            return _parse_num(self.range_mm.get(), 1, 1e5)
        except ValueError:
            return self._auto_range()

    def _scale(self):
        return (self.S / 2.0 - 18) / self._range()

    def to_px(self, x, y):
        sc = self._scale()
        return self.S / 2.0 + x * sc, self.S / 2.0 - y * sc

    def to_mm(self, px, py):
        sc = self._scale()
        return (px - self.S / 2.0) / sc, (self.S / 2.0 - py) / sc

    def _snap(self, x, y):
        if self.snap.get():
            try:
                g = _parse_num(self.grid_mm.get(), 0.01, 1e4)
                return round(x / g) * g, round(y / g) * g
            except ValueError:
                pass
        return round(x, 2), round(y, 2)

    def _hit(self, px, py, r=9):
        best, idx = r * r, None
        for i, (x, y) in enumerate(self.pts):
            qx, qy = self.to_px(x, y)
            d = (qx - px) ** 2 + (qy - py) ** 2
            if d <= best:
                best, idx = d, i
        return idx

    # -- mouse
    def on_press(self, e):
        i = self._hit(e.x, e.y)
        if i is None:
            q = list(self._snap(*self.to_mm(e.x, e.y)))
            j = nearest_edge(self.pts, q) if len(self.pts) >= 2 else len(self.pts) - 1
            self.pts.insert(j + 1, q)
            i = j + 1
            self._sync_text()
        self.drag = i
        self.redraw()

    def on_move(self, e):
        if self.drag is None:
            return
        self.pts[self.drag] = list(self._snap(*self.to_mm(e.x, e.y)))
        self.redraw()

    def on_release(self, _e=None):
        if self.drag is not None:
            self.drag = None
            self._sync_text()

    def on_delete(self, e):
        i = self._hit(e.x, e.y, r=11)
        if i is not None and len(self.pts) > 3:
            del self.pts[i]
            self._sync_text()
            self.redraw()

    # -- text / templates / files
    def _sync_text(self):
        self.txt.delete("1.0", "end")
        self.txt.insert("1.0", "\n".join("%s, %s" % (_fmt(x), _fmt(y)) for x, y in self.pts))

    def apply_text(self):
        try:
            pts = parse_points(self.txt.get("1.0", "end"))
            if len(pts) < 3:
                raise ValueError("enter at least 3 points")
        except ValueError as e:
            self.err.configure(text=str(e))
            return
        self.pts = pts
        self.range_mm.set(_fmt(self._auto_range()))
        self.redraw()

    def import_csv(self):
        path = filedialog.askopenfilename(parent=self.top, filetypes=[("Point lists", "*.csv *.txt"),
                                                                      ("All files", "*.*")])
        if not path:
            return
        try:
            with open(path, encoding="utf-8-sig") as fh:
                pts = parse_points(fh.read())
            if len(pts) < 3:
                raise ValueError("the file has fewer than 3 points")
        except (OSError, ValueError) as e:
            self.err.configure(text="Import failed: %s" % e)
            return
        self.pts = pts
        self._sync_text()
        self.range_mm.set(_fmt(self._auto_range()))
        self.redraw()

    def load_template(self):
        try:
            w, h = _parse_num(self.tw.get(), 1, 5000), _parse_num(self.th.get(), 1, 5000)
        except ValueError as e:
            self.err.configure(text="Template size: %s" % e)
            return
        self.pts = [[round(x, 3), round(y, 3)] for x, y in shape_template(self.tpl.get(), w, h)]
        self.smooth.set(self.tpl.get() in ("Airfoil (NACA 00xx)",))
        self._sync_text()
        self.range_mm.set(_fmt(self._auto_range()))
        self.redraw()

    def _sec(self):
        return {"kind": "custom", "points": [[float(x), float(y)] for x, y in self.pts],
                "smooth": bool(self.smooth.get()), "center": bool(self.center.get())}

    # -- drawing
    def redraw(self):
        cv, S = self.cv, self.S
        cv.delete("all")
        R, sc = self._range(), self._scale()
        try:
            g = _parse_num(self.grid_mm.get(), 0.01, 1e4)
        except ValueError:
            g = 5.0
        while g * sc < 9:
            g *= 2
        n = int(R / g) + 2
        for k in range(-n, n + 1):
            col = "#e2e8f0" if k % 5 == 0 else "#f1f5f9"
            px, _ = self.to_px(k * g, 0)
            _, py = self.to_px(0, k * g)
            cv.create_line(px, 0, px, S, fill=col)
            cv.create_line(0, py, S, py, fill=col)
        ox, oy = self.to_px(0, 0)
        cv.create_line(0, oy, S, oy, fill="#94a3b8")
        cv.create_line(ox, 0, ox, S, fill="#94a3b8")
        cv.create_text(S - 8, oy - 9, text="width (x)", anchor="e", fill=UI["muted"], font=F(8))
        cv.create_text(ox + 6, 10, text="up (y)", anchor="w", fill=UI["muted"], font=F(8))
        cv.create_text(6, S - 8, text="±%s mm" % _fmt(R), anchor="w", fill=UI["muted"], font=F(8))
        msg, ok = "", True
        try:
            sec = self._sec()
            P = custom_outline(dict(sec, center=False))
            flat = [c for x, y in P for c in self.to_px(x, y)]
            cv.create_polygon(*flat, fill="#bfdbfe", outline=UI["accent_dk"], width=2)
            A, (w, h) = polygon_signed_area(P), (float(np.ptp(P[:, 0])), float(np.ptp(P[:, 1])))
            try:
                I = offset_polygon(P, self.wall)
                cv.create_polygon(*[c for x, y in I for c in self.to_px(x, y)], fill="white", outline=UI["bad"],
                                  dash=(4, 3))
                Ai = polygon_signed_area(I)
                per = float(np.sum(np.linalg.norm(I - np.roll(I, -1, axis=0), axis=1)))
                msg = ("Outer %.1f × %.1f mm   ·   area %.0f mm²\nFlow area inside the %s mm wall %.0f mm²   ·   "
                       "hydraulic Ø %.1f mm" % (w, h, A, _fmt(self.wall), Ai, 4 * Ai / per))
            except ValueError as e:
                msg, ok = "Outer %.1f × %.1f mm – %s" % (w, h, e), False
            c = polygon_centroid(P)
            cx, cy = self.to_px(*c)
            cv.create_line(cx - 7, cy, cx + 7, cy, fill=UI["warn"], width=2)
            cv.create_line(cx, cy - 7, cx, cy + 7, fill=UI["warn"], width=2)
            if self.center.get():
                cv.create_text(cx + 9, cy - 9, text="placed on the duct axis", anchor="w", fill="#92400e", font=F(8))
        except ValueError as e:
            msg, ok = str(e), False
        if len(self.pts) >= 2:
            raw = [c for x, y in self.pts + self.pts[:1] for c in self.to_px(x, y)]
            cv.create_line(*raw, fill="#64748b", dash=(2, 3))
        for i, (x, y) in enumerate(self.pts):
            px, py = self.to_px(x, y)
            col = UI["warn"] if i == self.drag else UI["accent_dk"]
            cv.create_rectangle(px - 4, py - 4, px + 4, py + 4, fill="white", outline=col, width=2)
            cv.create_text(px + 7, py + 7, text=str(i + 1), anchor="nw", fill=UI["muted"], font=F(7))
        self.info.configure(text=msg, fg=UI["text2"] if ok else UI["bad"])
        self.err.configure(text="")

    def ok(self):
        sec = self._sec()
        try:
            P = custom_outline(sec)
            offset_polygon(P, self.wall)
        except ValueError as e:
            self.err.configure(text="Cannot use this shape: %s" % e)
            return
        self.result = sec
        self.top.destroy()


class AutoDuctApp:
    CARDS = [("length", "Centre-line length", "views"), ("bend", "Min bend radius", "bend"),
             ("clear", "Min clearance", "clear"), ("diff", "Max diffuser half-angle", "flow"),
             ("area", "Flow area in → out", "flow"), ("dh", "Hydraulic Ø in / out", "flow"),
             ("mass", "Mass (solid walls)", "3d"), ("com", "Centre of mass", "3d"),
             ("mesh", "Mesh", "3d"), ("router", "Router", "views"),
             ("twist", "Outlet twist correction", "3d"), ("wall", "Wall thickness", "sections")]

    def __init__(self, root):
        self.root = root
        self.cfg = _merge(DEFAULT_CFG, {})
        self.res = None
        self.fields = []
        self.loading = False
        self.scroll_areas = []
        self.plot_tabs = {}
        self.full_wins = {}
        self.tab_frames = {}
        self.worker = None
        self.pending = False
        self.queue = queue.Queue()
        self._debounce = None
        self._t0 = 0.0
        self.sel_obstacle = None
        self.station_frac = 0.5
        self._rows = {}
        self.check_cards = []
        self._setup_look()
        self.live = tk.BooleanVar(value=True)
        self.failed_only = tk.BooleanVar(value=False)
        self.opt = {k: tk.BooleanVar(value=True) for k in
                    ("shaded", "show_ctrl", "show_obs", "show_com", "show_station")}
        self._build()
        self._bind_keys()
        self.preset.set("battery_cooling")
        self.load_cfg(SCENARIOS["battery_cooling"])
        self.request_generate(immediate=True)

    # ---------------------------------------------------------------- look & feel
    def _setup_look(self):
        root = self.root
        try:
            fams = set(tkfont.families(root))
        except Exception:
            fams = set()
        for cand in ("Segoe UI", "Inter", "Helvetica Neue", "Ubuntu", "DejaVu Sans", "Helvetica"):
            if cand in fams:
                _FONT[0] = cand
                break
        for cand in ("Cascadia Mono", "Consolas", "Menlo", "DejaVu Sans Mono", "Courier New"):
            if cand in fams:
                _MONO[0] = cand
                break
        try:
            if sys.platform == "win32":
                scale = float(root.tk.call("tk", "scaling")) / (96.0 / 72.0)
            else:
                scale = float(root.winfo_fpixels("1i")) / 96.0
        except Exception:
            scale = 1.0
        scale = min(max(scale, 1.0), 3.0)
        self.scale = scale
        self.fig_dpi = 100.0 * scale  # text in the plots keeps its size on 125 % / 150 % screens
        root.configure(bg=UI["bg"])
        root.option_add("*TCombobox*Listbox.font", F(10))
        root.option_add("*TCombobox*Listbox.selectBackground", UI["accent"])
        st = ttk.Style(root)
        try:
            st.theme_use("clam")
        except Exception:
            pass
        bd = dict(bordercolor=UI["border"], lightcolor=UI["border"], darkcolor=UI["border"])
        st.configure(".", background=UI["card"], foreground=UI["text"], font=F(10), **bd)
        st.configure("TFrame", background=UI["card"])
        st.configure("TButton", padding=(10, 5), background="#f1f5f9", foreground=UI["text"], relief="flat",
                     **bd)
        st.map("TButton", background=[("pressed", "#cbd5e1"), ("active", "#e2e8f0")])
        st.configure("Accent.TButton", background=UI["accent"], foreground="white", font=F(10, "bold"),
                     padding=(16, 7), bordercolor=UI["accent"], lightcolor=UI["accent"], darkcolor=UI["accent"])
        st.map("Accent.TButton", background=[("pressed", "#1e40af"), ("active", UI["accent_dk"])])
        st.configure("Attn.TButton", background=UI["warn"], foreground="white", font=F(10, "bold"),
                     padding=(16, 7), bordercolor=UI["warn"], lightcolor=UI["warn"], darkcolor=UI["warn"])
        st.map("Attn.TButton", background=[("active", "#b45309")])
        st.configure("Dark.TButton", background=UI["header2"], foreground="white", padding=(12, 7),
                     bordercolor=UI["header2"], lightcolor=UI["header2"], darkcolor=UI["header2"])
        st.map("Dark.TButton", background=[("active", "#334155")])
        st.configure("Small.TButton", padding=(6, 3), font=F(9), width=-4)
        for s in ("TSpinbox", "TEntry", "TCombobox"):
            st.configure(s, fieldbackground="white", padding=4, arrowsize=int(12 * scale), **bd)
            st.configure("Bad." + s, fieldbackground=UI["bad_bg"], padding=4, bordercolor=UI["bad"],
                         lightcolor=UI["bad"], darkcolor=UI["bad"], arrowsize=int(12 * scale))
        st.map("TCombobox", fieldbackground=[("readonly", "white")])
        st.configure("TCheckbutton", background=UI["card"], foreground=UI["text2"], font=F(9))
        st.map("TCheckbutton", background=[("active", UI["card"])])
        st.configure("Header.TCheckbutton", background=UI["header"], foreground="#cbd5e1", font=F(9),
                     indicatorbackground=UI["header2"], indicatorforeground="white")
        st.map("Header.TCheckbutton", background=[("active", UI["header"])],
               indicatorbackground=[("selected", UI["accent"])])
        st.configure("TNotebook", background=UI["bg"], borderwidth=0, tabmargins=(0, 4, 0, 0))
        st.configure("TNotebook.Tab", padding=(12, 7), background="#e2e8f0", foreground=UI["muted"],
                     font=F(10), **bd)
        st.map("TNotebook.Tab", background=[("selected", UI["card"]), ("active", "#f1f5f9")],
               foreground=[("selected", UI["text"])])
        st.configure("Treeview", rowheight=int(24 * scale), font=F(9), fieldbackground="white", **bd)
        st.configure("Treeview.Heading", font=F(9, "bold"), background="#f1f5f9", relief="flat")
        st.map("Treeview", background=[("selected", "#fde68a")], foreground=[("selected", UI["text"])])
        st.configure("Horizontal.TProgressbar", background=UI["accent"], troughcolor="#e2e8f0", thickness=6)
        st.configure("TScale", background=UI["card"])
        st.configure("TPanedwindow", background=UI["bg"])
        self.img = {}
        for key, color in (("ok", UI["ok"]), ("bad", UI["bad"]), ("warn", UI["warn"])):
            im = tk.PhotoImage(width=12, height=12)
            for yy in range(12):
                for xx in range(12):
                    if (xx - 5.5) ** 2 + (yy - 5.5) ** 2 <= 4.6 ** 2:
                        im.put(color, (xx, yy))
            self.img[key] = im
        self.img["none"] = tk.PhotoImage(width=12, height=12)

    # ---------------------------------------------------------------- layout
    def _build(self):
        self._build_header()
        self._build_status()
        body = ttk.Panedwindow(self.root, orient="horizontal")
        body.pack(fill="both", expand=True, padx=10, pady=(10, 8))
        left = tk.Frame(body, bg=UI["bg"], width=int(395 * self.scale))
        left.pack_propagate(False)
        right = tk.Frame(body, bg=UI["bg"])
        body.add(left, weight=0)
        body.add(right, weight=1)
        self._build_sidebar(left)
        self._build_tabs(right)

    def _build_header(self):
        h = tk.Frame(self.root, bg=UI["header"])
        h.pack(fill="x")
        logo = tk.Canvas(h, width=34, height=34, bg=UI["header"], highlightthickness=0)
        logo.create_oval(3, 3, 31, 31, fill=UI["accent"], outline="")
        logo.create_arc(9, 9, 37, 37, start=90, extent=90, style="arc", outline="white", width=4)
        logo.pack(side="left", padx=(16, 10), pady=12)
        t = tk.Frame(h, bg=UI["header"])
        t.pack(side="left")
        tk.Label(t, text="AutoDuct", bg=UI["header"], fg="white", font=F(15, "bold")).pack(anchor="w")
        tk.Label(t, text="Constraint-driven cooling-duct design", bg=UI["header"], fg="#94a3b8",
                 font=F(9)).pack(anchor="w")
        self.pill = tk.Label(h, text="  READY  ", bg=UI["header2"], fg="#cbd5e1", font=F(9, "bold"), padx=8, pady=4)
        self.pill.pack(side="left", padx=24)
        self.btn_gen = ttk.Button(h, text="▶  Generate", style="Accent.TButton",
                                  command=lambda: self.request_generate(immediate=True))
        self.btn_gen.pack(side="right", padx=(6, 16), pady=12)
        _Tip(self.btn_gen, "Build the duct now (F5)")
        b = ttk.Button(h, text="⬇  Export", style="Dark.TButton", command=self.export)
        b.pack(side="right", padx=6, pady=12)
        _Tip(b, "Write STL (ASCII + binary), OBJ, PNG report, TXT/JSON report and the config (Ctrl+E)")
        cb = ttk.Checkbutton(h, text="Live update", variable=self.live, style="Header.TCheckbutton",
                             command=self._live_toggled)
        cb.pack(side="right", padx=12)
        _Tip(cb, "Rebuild automatically a moment after you change any value")

    def _build_status(self):
        sb = tk.Frame(self.root, bg=UI["card"], highlightthickness=1, highlightbackground=UI["border"])
        sb.pack(side="bottom", fill="x")
        self.status_dot = tk.Label(sb, text="●", bg=UI["card"], fg=UI["muted"], font=F(10))
        self.status_dot.pack(side="left", padx=(12, 4), pady=5)
        self.status_lbl = tk.Label(sb, text="Ready", bg=UI["card"], fg=UI["text2"], font=F(9), anchor="w")
        self.status_lbl.pack(side="left")
        self.progress = ttk.Progressbar(sb, mode="indeterminate", length=140, style="Horizontal.TProgressbar")
        self.chips = tk.Label(sb, text="", bg=UI["card"], fg=UI["muted"], font=FM(9))
        self.chips.pack(side="right", padx=12)

    def _card(self, parent, title, opened=True):
        c = _Collapsible(parent, title, opened)
        c.frame.pack(fill="x", padx=(0, 6), pady=(0, 8))
        return c

    def _build_sidebar(self, left):
        sc = _Scroll(self, left, UI["bg"])
        sc.outer.pack(fill="both", expand=True)
        p = sc.inner
        self.side_scroll = sc

        c = self._card(p, "Scenario")
        tk.Label(c.body, text="Preset", bg=UI["card"], fg=UI["text2"], font=F(9)).grid(row=0, column=0, sticky="w")
        self.preset = ttk.Combobox(c.body, values=list(SCENARIOS), state="readonly", width=22)
        self.preset.grid(row=0, column=1, columnspan=2, sticky="ew", pady=3)
        self.preset.bind("<<ComboboxSelected>>", lambda e: self._load_preset())
        bf = tk.Frame(c.body, bg=UI["card"])
        bf.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        for txt, cmd, tip in (("Open…", self.open_json, "Load a design from a JSON file (Ctrl+O)"),
                              ("Save…", self.save_json, "Save the current design to JSON (Ctrl+S)"),
                              ("Edit JSON…", self.edit_json, "Edit every parameter as raw JSON"),
                              ("Reset", self._load_preset, "Reload the selected preset")):
            b = ttk.Button(bf, text=txt, style="Small.TButton", command=cmd)
            b.pack(side="left", padx=(0, 4))
            _Tip(b, tip)
        self._rows[id(c.body)] = 2
        self.card_name = c

        self.card_in = self._card(p, "Inlet", opened=False)
        self._port_fields(self.card_in.body, "inlet")
        self.card_out = self._card(p, "Outlet", opened=False)
        self._port_fields(self.card_out.body, "outlet")

        c = self._card(p, "Constraints")
        self.card_con = c
        b = c.body
        self.num(b, "Clearance gap", ("clearance_gap",), 0, 500, 1, "mm",
                 tip="Minimum air gap between the outer duct surface and every keep-out volume")
        self.num(b, "Min bend factor", ("min_bend_factor",), 0, 20, 0.1, "× D",
                 tip="Minimum centre-line radius = factor × largest section dimension")
        self.num(b, "Max diffuser angle", ("max_diffuser_half_angle_deg",), 0.5, 45, 0.5, "°",
                 tip="Largest allowed equivalent-cone half-angle where the flow area grows")
        self.pair(b, "Transition zone", ("transition",), 0, 1, 0.05, "of path",
                  tip="Start / end of the inlet→outlet shape change, as fractions of the path length")
        self.flag(b, "Auto-lengthen transition if the angle is exceeded", ("auto_transition",))
        self.num(b, "Min printable wall", ("min_wall",), 0, 20, 0.1, "mm")

        c = self._card(p, "Duct body", opened=False)
        self.card_body = c
        b = c.body
        self.num(b, "Wall thickness", ("wall",), 0.2, 50, 0.1, "mm")
        self.num(b, "Straight run at inlet", ("straight_in",), 0, 5000, 5, "mm",
                 tip="Length of straight duct behind the inlet flange")
        self.num(b, "Straight run at outlet", ("straight_out",), 0, 5000, 5, "mm")
        self.flag(b, "Rotate sections to match the outlet 'up' axis", ("align_outlet_up",))
        self.num(b, "Material density", ("density_g_cm3",), 0.05, 25, 0.01, "g/cm³",
                 tip="Used for the mass and centre of mass (ABS ≈ 1.04, PETG ≈ 1.27, PLA ≈ 1.24)")

        c = self._card(p, "Obstacles (keep-out volumes)")
        self.card_obs = c
        self._obstacle_panel(c.body)

        c = self._card(p, "Advanced", opened=False)
        b = c.body
        self.text(b, "Design name", ("name",), tip="Used as the file name when exporting")
        self.num(b, "Control points", ("n_ctrl",), 5, 40, 1, "", integer=True,
                 tip="More points = more freedom to route around obstacles (and more wiggle)")
        self.num(b, "Spline degree", ("degree",), 2, 5, 1, "", integer=True)
        self.num(b, "Router iterations", ("max_iter",), 20, 10000, 50, "", integer=True)
        self.num(b, "Chord tolerance", ("chord_tol",), 0.005, 5, 0.01, "mm",
                 tip="Max deviation of the STL facets from the true surface")
        self.num(b, "Angle tolerance", ("angle_tol_deg",), 0.5, 45, 0.5, "°")
        tk.Frame(p, bg=UI["bg"], height=10).pack()

    def _port_fields(self, b, which):
        self.vec(b, "Position", (which, "pos"), 5, unit="mm")
        self.axis(b, "Flow direction", (which, "dir"), tip="Direction the air travels through this flange. "
                  "Pick an axis or type three numbers, e.g. '1, 0.5, 0'")
        self.axis(b, "Up axis", (which, "up"), tip="Which way the section's height (h) points")
        self.section_fields(b, which)

    # ---------------------------------------------------------------- form helpers
    def _next(self, body):
        r = self._rows.get(id(body), 0)
        self._rows[id(body)] = r + 1
        return r

    def _label(self, body, r, text, tip=None):
        lbl = tk.Label(body, text=text, bg=UI["card"], fg=UI["text2"], font=F(9), anchor="w")
        lbl.grid(row=r, column=0, sticky="w", pady=3, padx=(0, 10))
        if tip:
            _Tip(lbl, tip)
        return lbl

    def _unit(self, body, r, unit):
        if unit:
            tk.Label(body, text=unit, bg=UI["card"], fg=UI["muted"], font=F(8)).grid(row=r, column=2, sticky="w",
                                                                                    padx=(6, 0))

    def _field(self, var, get, put, widgets, base):
        f = {"var": var, "get": get, "put": put, "widgets": widgets, "base": base}
        self.fields.append(f)
        var.trace_add("write", lambda *a, f=f: self._on_field(f))
        return f

    def _mark(self, f, ok):
        for w in f["widgets"]:
            try:
                w.configure(style=f["base"] if ok else "Bad." + f["base"])
            except Exception:
                pass

    def _on_field(self, f):
        if self.loading:
            return
        try:
            f["put"](f["var"].get())
        except (ValueError, TypeError, KeyError, IndexError) as e:
            self._mark(f, False)
            self._set_status("Invalid value – %s" % (e or "check the highlighted field"), "bad")
            return
        self._mark(f, True)
        self._cfg_changed()

    def _spin(self, parent, var, lo, hi, inc, width=9):
        return ttk.Spinbox(parent, textvariable=var, from_=lo, to=hi, increment=inc, width=width)

    def num(self, body, label, path, lo, hi, inc, unit="", integer=False, tip=None):
        r = self._next(body)
        self._label(body, r, label, tip)
        var = tk.StringVar()
        sp = self._spin(body, var, lo, hi, inc)
        sp.grid(row=r, column=1, sticky="ew", pady=3)
        self._unit(body, r, unit)

        def put(s, path=path):
            set_path(self.cfg, path, _parse_num(s, lo, hi, integer))
        return self._field(var, lambda path=path: _fmt(get_path(self.cfg, path)), put, [sp], "TSpinbox")

    def pair(self, body, label, path, lo, hi, inc, unit="", tip=None):
        r = self._next(body)
        self._label(body, r, label, tip)
        fr = tk.Frame(body, bg=UI["card"])
        fr.grid(row=r, column=1, sticky="ew", pady=3)
        self._unit(body, r, unit)
        vars_, spins = [], []
        for i in range(2):
            v = tk.StringVar()
            sp = self._spin(fr, v, lo, hi, inc, width=5)
            sp.pack(side="left", fill="x", expand=True, padx=(0 if i == 0 else 4, 0))
            if i == 0:
                tk.Label(fr, text="to", bg=UI["card"], fg=UI["muted"], font=F(8)).pack(side="left", padx=(4, 0))
            vars_.append(v)
            spins.append(sp)

        def put(_s):
            a, b_ = (_parse_num(v.get(), lo, hi) for v in vars_)
            if a >= b_:
                raise ValueError("start must be smaller than end")
            set_path(self.cfg, path, [a, b_])
        for i, v in enumerate(vars_):
            self._field(v, lambda i=i: _fmt(get_path(self.cfg, path)[i]), put, spins, "TSpinbox")

    def vec(self, body, label, path, inc, lo=-1e5, hi=1e5, unit="mm"):
        r = self._next(body)
        self._label(body, r, label)
        fr = tk.Frame(body, bg=UI["card"])
        fr.grid(row=r, column=1, sticky="ew", pady=3)
        self._unit(body, r, unit)
        for i, (ax, col) in enumerate(zip("xyz", ("#dc2626", "#16a34a", "#2563eb"))):
            tk.Label(fr, text=ax, fg=col, bg=UI["card"], font=F(8, "bold")).pack(side="left",
                                                                                padx=(0 if i == 0 else 5, 2))
            var = tk.StringVar()
            sp = self._spin(fr, var, lo, hi, inc, width=5)
            sp.pack(side="left", fill="x", expand=True)
            p = tuple(path) + (i,)

            def put(s, p=p):
                set_path(self.cfg, p, _parse_num(s, lo, hi))
            self._field(var, lambda p=p: _fmt(get_path(self.cfg, p)), put, [sp], "TSpinbox")

    def axis(self, body, label, path, tip=None):
        r = self._next(body)
        self._label(body, r, label, tip)
        var = tk.StringVar()
        cb = ttk.Combobox(body, textvariable=var, values=list(AXES), width=12)
        cb.grid(row=r, column=1, sticky="ew", pady=3)

        def put(s):
            set_path(self.cfg, path, parse_axis(s))
        self._field(var, lambda: axis_label(get_path(self.cfg, path)), put, [cb], "TCombobox")

    def flag(self, body, label, path):
        r = self._next(body)
        var = tk.BooleanVar()
        cb = ttk.Checkbutton(body, text=label, variable=var)
        cb.grid(row=r, column=0, columnspan=3, sticky="w", pady=3)

        def put(v):
            set_path(self.cfg, path, bool(v))
        self._field(var, lambda: bool(get_path(self.cfg, path)), put, [], "TCheckbutton")

    def text(self, body, label, path, tip=None):
        r = self._next(body)
        self._label(body, r, label, tip)
        var = tk.StringVar()
        e = ttk.Entry(body, textvariable=var, width=12)
        e.grid(row=r, column=1, sticky="ew", pady=3)

        def put(s):
            s = s.strip()
            if not s or any(ch in s for ch in '\\/:*?"<>|'):
                raise ValueError("use a plain file name")
            set_path(self.cfg, path, s)
        self._field(var, lambda: str(get_path(self.cfg, path)), put, [e], "TEntry")

    def section_fields(self, body, which):
        r = self._next(body)
        self._label(body, r, "Section shape")
        kind = tk.StringVar()
        cbk = ttk.Combobox(body, textvariable=kind, values=["circle", "ellipse", "rect", "custom"], state="readonly",
                           width=12)
        cbk.grid(row=r, column=1, sticky="ew", pady=3)
        rows = {}
        for key, lab, lo, inc, tip in (("w", "Width", 1, 1, "Outer width (diameter for a circle)"),
                                       ("h", "Height", 1, 1, "Outer height, measured along the up axis"),
                                       ("corner", "Corner radius", 0, 1, "Outer corner radius of the rectangle")):
            rr = self._next(body)
            lbl = self._label(body, rr, lab, tip)
            v = tk.StringVar()
            sp = self._spin(body, v, lo, 5000, inc)
            sp.grid(row=rr, column=1, sticky="ew", pady=3)
            self._unit(body, rr, "mm")
            rows[key] = (v, sp, lbl)
        rr = self._next(body)
        eb = ttk.Button(body, text="✎  Draw / edit custom shape…", command=lambda: self.edit_shape(which))
        eb.grid(row=rr, column=0, columnspan=3, sticky="ew", pady=(4, 2))
        rows["edit"] = eb
        sec_path = (which, "section")

        def rebuild(_s=None):
            k = kind.get()
            if k == "custom":
                prev = get_path(self.cfg, sec_path)
                if prev.get("kind") != "custom":          # switching to custom: start from the current size
                    w = _parse_num(rows["w"][0].get(), 1, 5000)
                    h = w if prev.get("kind", "circle") == "circle" else _parse_num(rows["h"][0].get(), 1, 5000)
                    set_path(self.cfg, sec_path, {"kind": "custom", "points": shape_template("Rectangle", w, h),
                                                  "smooth": False, "center": True})
                    self.root.after(60, lambda: self.edit_shape(which))
                self._section_states(which)
                return
            sec = {"kind": k, "w": _parse_num(rows["w"][0].get(), 1, 5000)}
            if k != "circle":
                sec["h"] = _parse_num(rows["h"][0].get(), 1, 5000)
            if k == "rect":
                sec["corner"] = _parse_num(rows["corner"][0].get(), 0, 2500)
            set_path(self.cfg, sec_path, sec)
            self._section_states(which)

        sec = lambda: get_path(self.cfg, sec_path)

        def dim(i):
            s_ = sec()
            if s_.get("kind") == "custom":                # show the drawn shape's size in the disabled fields
                try:
                    return _fmt(round(section_size(s_)[i], 1))
                except ValueError:
                    return "60"
            return _fmt(s_["w"] if i == 0 else s_.get("h", s_["w"]))
        self._field(kind, lambda: sec().get("kind", "circle"), rebuild, [cbk], "TCombobox")
        self._field(rows["w"][0], lambda: dim(0), rebuild, [rows["w"][1]], "TSpinbox")
        self._field(rows["h"][0], lambda: dim(1), rebuild, [rows["h"][1]], "TSpinbox")
        self._field(rows["corner"][0], lambda: _fmt(sec().get("corner", 0)), rebuild, [rows["corner"][1]],
                    "TSpinbox")
        if not hasattr(self, "_sec_rows"):
            self._sec_rows = {}
        self._sec_rows[which] = (kind, rows)

    def _section_states(self, which):
        kind, rows = self._sec_rows[which]
        k = kind.get()
        rows["w"][2].configure(text="Diameter" if k == "circle" else "Width")
        rows["edit"].state(["!disabled"] if k == "custom" else ["disabled"])
        for key, on in (("w", k != "custom"), ("h", k not in ("circle", "custom")), ("corner", k == "rect")):
            rows[key][1].state(["!disabled"] if on else ["disabled"])
            rows[key][2].configure(fg=UI["text2"] if on else "#cbd5e1")

    def edit_shape(self, which):
        sec = self.cfg[which]["section"]
        ed = _ShapeEditor(self, which, sec)
        if ed.result is None:
            return
        self.cfg[which]["section"] = ed.result
        kind = self._sec_rows[which][0]
        self.loading = True
        try:
            kind.set("custom")
        finally:
            self.loading = False
        self.loading = True
        try:
            for i, key in enumerate(("w", "h")):
                self._sec_rows[which][1][key][0].set(_fmt(round(section_size(ed.result)[i], 1)))
        finally:
            self.loading = False
        self._section_states(which)
        self._cfg_changed()

    # ---------------------------------------------------------------- obstacles
    def _obstacle_panel(self, b):
        cols = ("name", "type", "geom")
        tv = ttk.Treeview(b, columns=cols, show="headings", height=5, selectmode="browse")
        for c_, t_, w_ in (("name", "Name", 110), ("type", "Type", 52), ("geom", "Geometry (mm)", 200)):
            tv.heading(c_, text=t_, anchor="w")
            tv.column(c_, width=int(w_ * self.scale), anchor="w", stretch=(c_ == "geom"))
        tv.grid(row=0, column=0, columnspan=3, sticky="ew")
        tv.bind("<<TreeviewSelect>>", self._on_obs_select)
        tv.bind("<Double-1>", lambda e: self.edit_obstacle())
        tv.bind("<Delete>", lambda e: self.delete_obstacle())
        self.obs_tree = tv
        bf = tk.Frame(b, bg=UI["card"])
        bf.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        for txt, cmd in (("+ Box", lambda: self.add_obstacle("box")), ("+ Sphere", lambda: self.add_obstacle("sphere")),
                         ("Edit", self.edit_obstacle), ("Copy", self.copy_obstacle), ("Delete", self.delete_obstacle)):
            ttk.Button(bf, text=txt, style="Small.TButton", command=cmd).pack(side="left", padx=(0, 4))
        tk.Label(b, text="Select a row to highlight it in the plots · double-click to edit",
                 bg=UI["card"], fg=UI["muted"], font=F(8)).grid(row=2, column=0, columnspan=3, sticky="w", pady=(4, 0))

    def _refresh_obstacles(self):
        tv = self.obs_tree
        for iid in tv.get_children():
            tv.delete(iid)
        for i, ob in enumerate(self.cfg["obstacles"]):
            tv.insert("", "end", iid=str(i), values=(ob.get("name", "%s %d" % (ob["type"], i + 1)), ob["type"],
                                                     _obstacle_text(ob)))
        n = len(self.cfg["obstacles"])
        if self.sel_obstacle is not None and self.sel_obstacle < n:
            tv.selection_set(str(self.sel_obstacle))
        else:
            self.sel_obstacle = None
        self.card_obs.badge.configure(text="%d defined" % n if n else "none")

    def _on_obs_select(self, _e=None):
        sel = self.obs_tree.selection()
        new = int(sel[0]) if sel else None
        if new != self.sel_obstacle:
            self.sel_obstacle = new
            self._invalidate(("3d", "views", "clear"))

    def _obstacle_dialog(self, ob, title):
        d = tk.Toplevel(self.root)
        d.title(title)
        d.configure(bg=UI["card"])
        d.transient(self.root)
        d.resizable(False, False)
        fr = tk.Frame(d, bg=UI["card"])
        fr.pack(padx=18, pady=14)
        fr.columnconfigure(1, weight=1)
        vars_ = {}

        def row(r, label, key, vals):
            tk.Label(fr, text=label, bg=UI["card"], fg=UI["text2"], font=F(9)).grid(row=r, column=0, sticky="w",
                                                                                   pady=4, padx=(0, 10))
            g = tk.Frame(fr, bg=UI["card"])
            g.grid(row=r, column=1, sticky="w")
            vs = []
            for i, x in enumerate(vals):
                if len(vals) == 3:
                    tk.Label(g, text="xyz"[i], bg=UI["card"], fg=("#dc2626", "#16a34a", "#2563eb")[i],
                             font=F(8, "bold")).pack(side="left", padx=(0 if i == 0 else 6, 2))
                v = tk.StringVar(value=_fmt(x))
                self._spin(g, v, -1e5, 1e5, 5, width=7).pack(side="left")
                vs.append(v)
            vars_[key] = vs

        tk.Label(fr, text="Name", bg=UI["card"], fg=UI["text2"], font=F(9)).grid(row=0, column=0, sticky="w", pady=4)
        name = tk.StringVar(value=ob.get("name", ""))
        ttk.Entry(fr, textvariable=name, width=28).grid(row=0, column=1, sticky="ew", pady=4)
        if ob["type"] == "box":
            row(1, "Min corner (mm)", "min", ob["min"])
            row(2, "Max corner (mm)", "max", ob["max"])
        else:
            row(1, "Centre (mm)", "c", ob["c"])
            row(2, "Radius (mm)", "r", [ob["r"]])
        err = tk.Label(fr, text="", bg=UI["card"], fg=UI["bad"], font=F(9))
        err.grid(row=3, column=0, columnspan=2, sticky="w")
        out = {}

        def ok(_e=None):
            try:
                new = {"type": ob["type"], "name": name.get().strip() or ob["type"]}
                for key, vs in vars_.items():
                    vals = [_parse_num(v.get()) for v in vs]
                    new[key] = vals if len(vals) == 3 else vals[0]
                if ob["type"] == "box" and any(a >= b_ for a, b_ in zip(new["min"], new["max"])):
                    raise ValueError("every min value must be smaller than the max value")
                if ob["type"] == "sphere" and new["r"] <= 0:
                    raise ValueError("radius must be positive")
            except ValueError as e:
                err.configure(text=str(e))
                return
            out.update(new)
            d.destroy()

        bf = tk.Frame(d, bg=UI["card"])
        bf.pack(fill="x", padx=18, pady=(0, 14))
        ttk.Button(bf, text="Cancel", command=d.destroy).pack(side="right")
        ttk.Button(bf, text="OK", style="Accent.TButton", command=ok).pack(side="right", padx=6)
        d.bind("<Return>", ok)
        d.bind("<Escape>", lambda e: d.destroy())
        d.grab_set()
        d.wait_window()
        return out or None

    def _mid(self):
        a, b_ = np.array(self.cfg["inlet"]["pos"], float), np.array(self.cfg["outlet"]["pos"], float)
        return [float(round(x)) for x in (a + b_) / 2.0]

    def add_obstacle(self, kind):
        c = self._mid()
        if kind == "box":
            ob = {"type": "box", "name": "new box", "min": [x - 50 for x in c], "max": [x + 50 for x in c]}
        else:
            ob = {"type": "sphere", "name": "new sphere", "c": c, "r": 50.0}
        new = self._obstacle_dialog(ob, "Add %s" % kind)
        if new:
            self.cfg["obstacles"].append(new)
            self.sel_obstacle = len(self.cfg["obstacles"]) - 1
            self._refresh_obstacles()
            self._cfg_changed()

    def edit_obstacle(self):
        i = self.sel_obstacle
        if i is None:
            self._set_status("Select an obstacle in the list first", "warn")
            return
        new = self._obstacle_dialog(self.cfg["obstacles"][i], "Edit obstacle")
        if new:
            self.cfg["obstacles"][i] = new
            self._refresh_obstacles()
            self._cfg_changed()

    def copy_obstacle(self):
        i = self.sel_obstacle
        if i is None:
            self._set_status("Select an obstacle in the list first", "warn")
            return
        ob = copy.deepcopy(self.cfg["obstacles"][i])
        ob["name"] = ob.get("name", ob["type"]) + " copy"
        self.cfg["obstacles"].append(ob)
        self.sel_obstacle = len(self.cfg["obstacles"]) - 1
        self._refresh_obstacles()
        self._cfg_changed()

    def delete_obstacle(self):
        i = self.sel_obstacle
        if i is None:
            self._set_status("Select an obstacle in the list first", "warn")
            return
        del self.cfg["obstacles"][i]
        self.sel_obstacle = None
        self._refresh_obstacles()
        self._cfg_changed()

    # ---------------------------------------------------------------- tabs
    def _build_tabs(self, right):
        self.nb = ttk.Notebook(right)
        self.nb.pack(fill="both", expand=True)
        for key, title in TAB_TITLES:
            if key == "overview":
                frame = self._build_overview(self.nb)
            elif key == "checks":
                frame = self._build_checks(self.nb)
            elif key == "report":
                frame = self._build_report(self.nb)
            else:
                pt = _PlotTab(self, self.nb, key, three_d=(key == "3d"))
                self.plot_tabs[key] = pt
                self._plot_controls(pt)
                frame = pt.frame
            self.tab_frames[key] = frame
            self.nb.add(frame, text=" %s " % title, image=self.img["none"], compound="left")
        self.nb.bind("<<NotebookTabChanged>>", self._on_tab)

    def _toggle(self, parent, text, key, affects):
        ttk.Checkbutton(parent, text=text, variable=self.opt[key],
                        command=lambda: self._invalidate(affects)).pack(side="left", padx=(0, 12))

    def _plot_controls(self, pt, full=False):
        b = pt.bar
        k = pt.key
        if full:
            ttk.Button(b, text="✕  Exit full screen (Esc)", style="Accent.TButton",
                       command=lambda: self.close_fullscreen(k)).pack(side="right", padx=(10, 0))
        else:
            fb = ttk.Button(b, text="⛶  Full screen", style="Small.TButton", command=lambda: self.open_fullscreen(k))
            fb.pack(side="right", padx=(10, 0))
            _Tip(fb, "Open this view in its own full-screen window (Esc closes it, F11 toggles full screen)")
        hint = {"3d": "Left / middle drag: rotate   ·   right drag: pan   ·   wheel: zoom",
                "views": "Wheel: zoom at the cursor   ·   toolbar Home: reset"}.get(
            k, "Wheel: zoom at the cursor   ·   toolbar Home: reset")
        if k == "3d":
            for txt, key in (("Shaded", "shaded"), ("Control polygon", "show_ctrl"), ("Keep-outs", "show_obs"),
                             ("Centre of mass", "show_com"), ("Selected section", "show_station")):
                self._toggle(b, txt, key, ("3d",))
            ttk.Button(b, text="Reset view", style="Small.TButton", command=pt.reset_view).pack(side="left")
        elif k == "views":
            for txt, key in (("Control polygon", "show_ctrl"), ("Keep-outs", "show_obs"),
                             ("Centre of mass", "show_com"), ("Selected section", "show_station")):
                self._toggle(b, txt, key, ("views",))
        elif k == "sections" and full:
            tk.Label(b, text="Move the station slider in the main window", bg=UI["card"], fg=UI["muted"],
                     font=F(9)).pack(side="left")
        elif k == "sections":
            tk.Label(b, text="Station along the path", bg=UI["card"], fg=UI["text2"], font=F(9)).pack(side="left")
            self.scale_st = ttk.Scale(b, from_=0.0, to=1.0, orient="horizontal", length=int(320 * self.scale),
                                      command=self._on_station)
            self.scale_st.set(self.station_frac)
            self.scale_st.pack(side="left", padx=10)
            for txt, v in (("Inlet", 0.0), ("Middle", 0.5), ("Outlet", 1.0)):
                ttk.Button(b, text=txt, style="Small.TButton",
                           command=lambda v=v: self.scale_st.set(v)).pack(side="left", padx=(0, 4))
            self.station_lbl = tk.Label(b, text="", bg=UI["card"], fg=UI["muted"], font=F(9))
            self.station_lbl.pack(side="left", padx=8)
        if hint:
            tk.Label(b, text=hint, bg=UI["card"], fg=UI["muted"], font=F(8)).pack(side="right")

    def _build_overview(self, parent):
        f = tk.Frame(parent, bg=UI["bg"])
        self.banner = tk.Frame(f, bg=UI["info_bg"])
        self.banner.pack(fill="x", padx=12, pady=(12, 8))
        self.banner_icon = tk.Label(self.banner, text="●", bg=UI["info_bg"], fg=UI["accent"], font=F(18, "bold"))
        self.banner_icon.pack(side="left", padx=(14, 10), pady=10)
        bt = tk.Frame(self.banner, bg=UI["info_bg"])
        bt.pack(side="left", fill="x", expand=True)
        self.banner_title = tk.Label(bt, text="Generating…", bg=UI["info_bg"], fg=UI["text"], font=F(13, "bold"),
                                     anchor="w")
        self.banner_title.pack(fill="x")
        self.banner_sub = tk.Label(bt, text="", bg=UI["info_bg"], fg=UI["text2"], font=F(9), anchor="w",
                                   justify="left", wraplength=900)
        self.banner_sub.pack(fill="x")
        grid = tk.Frame(f, bg=UI["bg"])
        grid.pack(fill="x", padx=6)
        self.cards = {}
        for n, (key, title, tab) in enumerate(self.CARDS):
            card = tk.Frame(grid, bg=UI["card"], highlightthickness=1, highlightbackground=UI["border"],
                            cursor="hand2")
            card.grid(row=n // 3, column=n % 3, sticky="nsew", padx=6, pady=6)
            strip = tk.Frame(card, bg=UI["border"], width=5)
            strip.pack(side="left", fill="y")
            inner = tk.Frame(card, bg=UI["card"])
            inner.pack(side="left", fill="both", expand=True, padx=12, pady=10)
            t = tk.Label(inner, text=title.upper(), bg=UI["card"], fg=UI["muted"], font=F(8, "bold"), anchor="w")
            t.pack(fill="x")
            v = tk.Label(inner, text="–", bg=UI["card"], fg=UI["text"], font=F(16, "bold"), anchor="w")
            v.pack(fill="x")
            s = tk.Label(inner, text="", bg=UI["card"], fg=UI["muted"], font=F(9), anchor="w")
            s.pack(fill="x")
            for w in (card, inner, t, v, s, strip):
                w.bind("<Button-1>", lambda e, tab=tab: self.show_tab(tab))
            self.cards[key] = (strip, v, s)
        for col in range(3):
            grid.columnconfigure(col, weight=1, uniform="cards")
        self.warn_box = tk.Frame(f, bg=UI["warn_bg"])
        self.warn_lbl = tk.Label(self.warn_box, text="", bg=UI["warn_bg"], fg="#92400e", font=F(9), justify="left",
                                 anchor="w", wraplength=900)
        self.warn_lbl.pack(fill="x", padx=14, pady=10)
        tk.Label(f, text="Tip: click any card to open the related plot. Red cards / red tab dots point to the "
                         "constraint that failed.", bg=UI["bg"], fg=UI["muted"], font=F(9)).pack(anchor="w",
                                                                                                 padx=14, pady=(4, 8))
        return f

    def _build_checks(self, parent):
        f = tk.Frame(parent, bg=UI["bg"])
        top = tk.Frame(f, bg=UI["bg"])
        top.pack(fill="x", padx=12, pady=(12, 6))
        self.check_summary = tk.Label(top, text="", bg=UI["bg"], fg=UI["text"], font=F(12, "bold"))
        self.check_summary.pack(side="left")
        cb = tk.Checkbutton(top, text="Failed only", variable=self.failed_only, bg=UI["bg"], fg=UI["text2"],
                            activebackground=UI["bg"], font=F(9), command=self._layout_checks, bd=0,
                            highlightthickness=0)
        cb.pack(side="right", padx=(8, 0))
        ttk.Button(top, text="Collapse all", style="Small.TButton",
                   command=lambda: [c.set_open(False) for c in self.check_cards]).pack(side="right", padx=4)
        ttk.Button(top, text="Expand all", style="Small.TButton",
                   command=lambda: [c.set_open(True) for c in self.check_cards]).pack(side="right", padx=4)
        self.check_scroll = _Scroll(self, f, UI["bg"])
        self.check_scroll.outer.pack(fill="both", expand=True, padx=(12, 4), pady=(0, 8))
        return f

    def _build_report(self, parent):
        f = tk.Frame(parent, bg=UI["card"])
        bar = tk.Frame(f, bg=UI["card"])
        bar.pack(fill="x", padx=12, pady=(10, 4))
        tk.Label(bar, text="Text report (same as the exported _report.txt)", bg=UI["card"], fg=UI["muted"],
                 font=F(9)).pack(side="left")
        ttk.Button(bar, text="Export all files…", style="Small.TButton", command=self.export).pack(side="right")
        ttk.Button(bar, text="Copy", style="Small.TButton", command=self._copy_report).pack(side="right", padx=4)
        self.report = tk.Text(f, font=FM(10), wrap="none", bg="#f8fafc", fg=UI["text"], relief="flat",
                              padx=14, pady=10, highlightthickness=1, highlightbackground=UI["border"])
        self.report.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.report.configure(state="disabled")
        return f

    # ---------------------------------------------------------------- events
    def _bind_keys(self):
        r = self.root
        r.bind("<F5>", lambda e: self.request_generate(immediate=True))
        r.bind("<Control-Return>", lambda e: self.request_generate(immediate=True))
        r.bind("<Control-s>", lambda e: self.save_json())
        r.bind("<Control-o>", lambda e: self.open_json())
        r.bind("<Control-e>", lambda e: self.export())
        r.bind_all("<MouseWheel>", self._on_wheel, add="+")
        r.bind_all("<Button-4>", self._on_wheel, add="+")
        r.bind_all("<Button-5>", self._on_wheel, add="+")
        # spinboxes / comboboxes must not change value when the user only wants to scroll the panel
        for cls in ("TSpinbox", "TCombobox"):
            for ev in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                r.bind_class(cls, ev, self._wheel_from_field)
        r.protocol("WM_DELETE_WINDOW", r.destroy)

    def _wheel_from_field(self, e):
        self._on_wheel(e)
        return "break"

    def _on_wheel(self, e):
        try:
            w = self.root.winfo_containing(e.x_root, e.y_root)
        except Exception:
            return None
        delta = getattr(e, "delta", 0)
        num = getattr(e, "num", 0)
        units = -3 if (num == 4 or delta > 0) else 3
        while w is not None:
            for sa in self.scroll_areas:
                if w is sa.canvas:
                    sa.scroll(units)
                    return "break"
            w = getattr(w, "master", None)
        return None

    def _on_tab(self, _e=None):
        k = self._current_key()
        if k in self.plot_tabs and self.plot_tabs[k].dirty:
            self._schedule_redraw(self.plot_tabs[k])

    def _current_key(self):
        try:
            cur = str(self.nb.select())
        except Exception:
            return None
        for k, fr in self.tab_frames.items():
            if str(fr) == cur:
                return k
        return None

    def show_tab(self, key):
        self.nb.select(self.tab_frames[key])

    def open_fullscreen(self, key):
        if key in self.full_wins:
            self.full_wins[key][0].lift()
            return
        top = tk.Toplevel(self.root)
        top.title("AutoDuct – %s   (Esc: close · F11: window / full screen)" % TAB_NAME[key])
        top.configure(bg=UI["card"])
        try:
            top.attributes("-fullscreen", True)
        except Exception:
            try:
                top.state("zoomed")
            except Exception:
                pass
        pt = _PlotTab(self, top, key, three_d=(key == "3d"))
        pt.frame.pack(fill="both", expand=True)
        self._plot_controls(pt, full=True)
        self.full_wins[key] = (top, pt)
        close = lambda e=None: self.close_fullscreen(key)
        top.bind("<Escape>", close)
        top.protocol("WM_DELETE_WINDOW", close)

        def toggle(_e=None):
            try:
                top.attributes("-fullscreen", not bool(top.attributes("-fullscreen")))
            except Exception:
                pass
        top.bind("<F11>", toggle)
        top.focus_set()
        self._schedule_redraw(pt)

    def close_fullscreen(self, key):
        top, _pt = self.full_wins.pop(key, (None, None))
        if top is not None:
            top.destroy()

    def _schedule_redraw(self, pt):
        if not pt.pending:
            pt.pending = True
            self.root.after(15, pt.redraw)

    def _invalidate(self, keys):
        cur = self._current_key()
        for k in keys:
            if k in self.full_wins:
                fpt = self.full_wins[k][1]
                fpt.dirty = True
                self._schedule_redraw(fpt)
            pt = self.plot_tabs.get(k)
            if pt is None:
                continue
            pt.dirty = True
            if k == cur:
                self._schedule_redraw(pt)

    def plot_opts(self):
        o = {k: bool(v.get()) for k, v in self.opt.items()}
        o["selected"] = self.sel_obstacle
        o["station"] = None
        if self.res is not None:
            K = self.res["outer3"].shape[0]
            o["station"] = int(round(self.station_frac * (K - 1)))
        return o

    def _on_station(self, v):
        frac = min(max(float(v), 0.0), 1.0)
        if self.res is None:
            self.station_frac = frac
            return
        K = self.res["outer3"].shape[0]
        old = int(round(self.station_frac * (K - 1)))
        self.station_frac = frac
        k = int(round(frac * (K - 1)))
        self._update_station_label()
        if k != old:
            self._invalidate(("sections", "3d", "views", "flow", "bend", "clear"))

    def _update_station_label(self):
        if self.res is None or not hasattr(self, "station_lbl"):
            return
        K = self.res["outer3"].shape[0]
        k = int(round(self.station_frac * (K - 1)))
        self.station_lbl.configure(text="s = %.0f mm  (%d / %d)" % (self.res["s"][k], k + 1, K))

    def _live_toggled(self):
        if self.live.get():
            self.request_generate()

    # ---------------------------------------------------------------- config I/O
    def load_cfg(self, cfg):
        self.cfg = _merge(DEFAULT_CFG, cfg)
        self.loading = True
        try:
            for f in self.fields:
                try:
                    f["var"].set(f["get"]())
                except Exception:
                    f["var"].set("")
                self._mark(f, True)
        finally:
            self.loading = False
        for which in ("inlet", "outlet"):
            self._section_states(which)
        self.sel_obstacle = None
        self._refresh_obstacles()
        self._refresh_badges()

    def _refresh_badges(self):
        v = lambda p: "(%s)" % ", ".join(_fmt(x) for x in p)
        for card, which in ((self.card_in, "inlet"), (self.card_out, "outlet")):
            c = self.cfg[which]
            card.badge.configure(text="%s at %s" % (_section_text(c["section"]), v(c["pos"])))
        self.card_body.badge.configure(text="wall %s mm" % _fmt(self.cfg["wall"]))
        self.card_con.badge.configure(text="gap %s mm · %s° max" % (_fmt(self.cfg["clearance_gap"]),
                                                                    _fmt(self.cfg["max_diffuser_half_angle_deg"])))

    def _cfg_changed(self):
        self._refresh_badges()
        if self.live.get():
            self.request_generate()
        else:
            self._set_status("Parameters changed – press Generate (F5)", "warn")
            self.btn_gen.configure(style="Attn.TButton")

    def _load_preset(self):
        name = self.preset.get()
        if name in SCENARIOS:
            self.load_cfg(SCENARIOS[name])
            self.request_generate(immediate=True)

    def open_json(self):
        path = filedialog.askopenfilename(filetypes=[("JSON", "*.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as fh:
                cfg = json.load(fh)
            if not isinstance(cfg, dict):
                raise ValueError("the file must contain a JSON object")
        except (OSError, ValueError) as e:
            messagebox.showerror("Could not open", str(e))
            return
        self.preset.set("")
        self.load_cfg(cfg)
        self.request_generate(immediate=True)

    def save_json(self):
        path = filedialog.asksaveasfilename(defaultextension=".json", initialfile=self.cfg["name"] + ".json",
                                            filetypes=[("JSON", "*.json")])
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(self.cfg, fh, indent=2)
            self._set_status("Saved %s" % os.path.basename(path), "ok")

    def edit_json(self):
        d = tk.Toplevel(self.root)
        d.title("Edit design as JSON")
        d.configure(bg=UI["card"])
        d.transient(self.root)
        txt = tk.Text(d, font=FM(10), width=70, height=32, relief="flat", bg="#f8fafc", padx=10, pady=8,
                      highlightthickness=1, highlightbackground=UI["border"], undo=True)
        txt.pack(fill="both", expand=True, padx=12, pady=(12, 6))
        txt.insert("1.0", json.dumps(self.cfg, indent=2))
        err = tk.Label(d, text="", bg=UI["card"], fg=UI["bad"], font=F(9), anchor="w")
        err.pack(fill="x", padx=12)

        def apply():
            try:
                cfg = json.loads(txt.get("1.0", "end"))
                if not isinstance(cfg, dict):
                    raise ValueError("must be a JSON object")
            except ValueError as e:
                err.configure(text="JSON error: %s" % e)
                return
            self.load_cfg(cfg)
            d.destroy()
            self.request_generate(immediate=True)

        bf = tk.Frame(d, bg=UI["card"])
        bf.pack(fill="x", padx=12, pady=(4, 12))
        ttk.Button(bf, text="Cancel", command=d.destroy).pack(side="right")
        ttk.Button(bf, text="Apply", style="Accent.TButton", command=apply).pack(side="right", padx=6)

    def export(self):
        if self.res is None:
            self._set_status("Nothing to export yet – generate first", "warn")
            return
        d = filedialog.askdirectory(title="Choose an export folder")
        if not d:
            return
        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        try:
            paths = export_all(self.res, d)
        except Exception as e:
            messagebox.showerror("Export failed", str(e))
            return
        finally:
            self.root.configure(cursor="")
        files = [os.path.basename(v) for v in paths.values() if isinstance(v, str)]
        self._set_status("Exported %d files to %s" % (len(files), d), "ok")
        messagebox.showinfo("Export complete", "Written to %s:\n\n%s" % (d, "\n".join(files)))

    def _copy_report(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.report.get("1.0", "end"))
        self._set_status("Report copied to the clipboard", "ok")

    # ---------------------------------------------------------------- generation (worker thread)
    def request_generate(self, immediate=False):
        if self._debounce is not None:
            self.root.after_cancel(self._debounce)
        self._debounce = self.root.after(0 if immediate else 450, self._start_generation)

    def _start_generation(self):
        self._debounce = None
        if self.worker is not None:
            self.pending = True                    # a newer request: run again when this one ends
            return
        cfg = copy.deepcopy(self.cfg)
        self._busy(True)
        self._t0 = time.perf_counter()

        def work(cfg=cfg):
            try:
                self.queue.put((generate_duct(cfg), None))
            except Exception as e:
                self.queue.put((None, e))
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()
        self.root.after(30, self._poll)

    def _poll(self):
        try:
            res, err = self.queue.get_nowait()
        except queue.Empty:
            self.root.after(30, self._poll)
            return
        self.worker = None
        dt = time.perf_counter() - self._t0
        if self.pending:                            # result is already out of date
            self.pending = False
            self._start_generation()
            return
        self._busy(False)
        self.btn_gen.configure(style="Accent.TButton")
        if err is not None:
            self._show_error(err)
        else:
            self.apply_result(res, dt)

    def _busy(self, on):
        if on:
            self.progress.pack(side="left", padx=12)
            self.progress.start(12)
            self._set_status("Generating…", "busy")
            self.pill.configure(text="  GENERATING…  ", bg=UI["header2"], fg="#93c5fd")
        else:
            self.progress.stop()
            self.progress.pack_forget()

    def _set_status(self, text, kind="info"):
        col = {"ok": UI["ok"], "bad": UI["bad"], "warn": UI["warn"], "busy": UI["accent"]}.get(kind, UI["muted"])
        self.status_dot.configure(fg=col)
        self.status_lbl.configure(text=text, fg=UI["bad"] if kind == "bad" else UI["text2"])

    def _show_error(self, err):
        msg = str(err) or err.__class__.__name__
        self._set_status("Generation failed – %s" % msg, "bad")
        self.pill.configure(text="  ERROR  ", bg=UI["bad"], fg="white")
        self._banner("bad", "✕", "The duct could not be generated", msg + "\nFix the value in the left panel; "
                     "the last valid design is still shown in the other tabs.")
        for k in ("overview", "checks"):
            self.nb.tab(self.tab_frames[k], image=self.img["bad"])

    def _banner(self, kind, icon, title, sub):
        bg = {"ok": UI["ok_bg"], "bad": UI["bad_bg"], "warn": UI["warn_bg"]}.get(kind, UI["info_bg"])
        fg = {"ok": UI["ok"], "bad": UI["bad"], "warn": UI["warn"]}.get(kind, UI["accent"])
        for w in (self.banner, self.banner_icon, self.banner_title, self.banner_sub, self.banner_title.master):
            w.configure(bg=bg)
        self.banner_icon.configure(text=icon, fg=fg)
        self.banner_title.configure(text=title)
        self.banner_sub.configure(text=sub)

    # ---------------------------------------------------------------- showing a result
    def apply_result(self, res, dt=0.0):
        self.res = res
        m = res["metrics"]
        checks = res["checks"]
        nfail = sum(1 for _, ok, _ in checks if not ok)
        for pt in self.plot_tabs.values():
            pt.dirty = True
        self._update_overview(res, dt, nfail)
        self._update_checks(res, nfail)
        self._update_report(res)
        self._update_tab_dots(res, nfail)
        self._update_station_label()
        self.chips.configure(text="L %.0f mm   R_min %s   gap %s   m %.0f g   CoM (%.0f, %.0f, %.0f)" % (
            m["path_length_mm"], ("%.0f mm" % m["min_bend_radius_mm"]) if m["min_bend_radius_mm"] < 1e5 else "∞",
            ("%.1f mm" % m["min_clearance_mm"]) if m["min_clearance_mm"] is not None else "–",
            m["mass_g_solid_walls"], *m["centre_of_mass_mm"]))
        if nfail:
            self.pill.configure(text="  ✕  %d CHECK%s FAILED  " % (nfail, "S" if nfail > 1 else ""),
                                bg=UI["bad"], fg="white")
            self._set_status("Generated in %.2f s – %d check(s) failed, see the red tabs" % (dt, nfail), "bad")
        else:
            self.pill.configure(text="  ✓  ALL CHECKS PASSED  ", bg=UI["ok"], fg="white")
            self._set_status("Generated in %.2f s – %d triangles, all %d checks passed"
                             % (dt, m["triangles"], len(checks)), "ok")
        k = self._current_key()
        if k in self.plot_tabs:
            self._schedule_redraw(self.plot_tabs[k])
        for _top, fpt in self.full_wins.values():
            fpt.dirty = True
            self._schedule_redraw(fpt)

    def _update_overview(self, res, dt, nfail):
        m, cfg = res["metrics"], res["cfg"]
        n = len(res["checks"])
        if nfail:
            names = [nm for nm, ok, _ in res["checks"] if not ok]
            self._banner("bad", "✕", "%d of %d checks failed" % (nfail, n),
                         "Failed: " + "; ".join(names) + ".\nClick a red card or open the Checks tab for the fix.")
        else:
            self._banner("ok", "✓", "All %d checks passed – ready to print" % n,
                         "%s · %d triangles · generated in %.2f s" % (m["name"], m["triangles"], dt))
        def card(key, state, value, sub):
            strip, v, s = self.cards[key]
            strip.configure(bg={"ok": UI["ok"], "bad": UI["bad"], "warn": UI["warn"]}.get(state, "#93c5fd"))
            v.configure(text=value, fg=UI["bad"] if state == "bad" else UI["text"])
            s.configure(text=sub)
        ok = lambda b: "ok" if b else "bad"
        card("length", "info", "%.0f mm" % m["path_length_mm"],
             "straight runs %s / %s mm" % (_fmt(cfg["straight_in"]), _fmt(cfg["straight_out"])))
        R = m["min_bend_radius_mm"]
        card("bend", ok(R >= m["required_bend_radius_mm"] - 1e-6), ("%.0f mm" % R) if R < 1e5 else "straight",
             "required ≥ %.0f mm" % m["required_bend_radius_mm"])
        if m["min_clearance_mm"] is None:
            card("clear", "info", "–", "no keep-out volumes defined")
        else:
            gap = float(cfg["clearance_gap"])
            card("clear", ok(m["min_clearance_mm"] >= gap - 1e-6), "%.1f mm" % m["min_clearance_mm"],
                 "required ≥ %.1f mm" % gap)
        lim = float(cfg["max_diffuser_half_angle_deg"])
        card("diff", ok(m["max_diffuser_half_angle_deg"] <= lim + 1e-6), "%.2f°" % m["max_diffuser_half_angle_deg"],
             "limit %.1f°%s" % (lim, "  ·  area shrinks (nozzle)" if m["area_ratio_out_over_in"] < 1 else ""))
        card("area", "info", "%.0f → %.0f mm²" % (m["inlet_flow_area_mm2"], m["outlet_flow_area_mm2"]),
             "ratio out/in %.2f" % m["area_ratio_out_over_in"])
        card("dh", "info", "%.1f / %.1f mm" % (m["hydraulic_diameter_in_mm"], m["hydraulic_diameter_out_mm"]),
             "4 × area / wetted perimeter")
        card("mass", "info", "%.1f g" % m["mass_g_solid_walls"],
             "%.1f cm³ at %s g/cm³" % (m["volume_mm3"] / 1000.0, _fmt(cfg["density_g_cm3"])))
        card("com", "info", "(%.0f, %.0f, %.0f)" % tuple(m["centre_of_mass_mm"]), "mm, x / y / z in the design frame")
        card("mesh", ok(m["watertight"] and m["euler_characteristic"] == 0), "%d triangles" % m["triangles"],
             "%s · χ = %d · %d × %d grid" % ("watertight" if m["watertight"] else "NOT watertight",
                                             m["euler_characteristic"], m["points_per_ring"], m["stations"]))
        card("router", ok(m["router_feasible"]), "Feasible" if m["router_feasible"] else "Not feasible",
             "%d start(s) tried, %d iterations" % (m["router_candidates_tried"], m["router_iterations"]))
        card("twist", "info", "%.1f°" % m["twist_correction_deg"], "roll added to meet the outlet up axis")
        card("wall", ok(float(cfg["wall"]) >= float(cfg["min_wall"]) - 1e-9), "%s mm" % _fmt(cfg["wall"]),
             "printable minimum %s mm" % _fmt(cfg["min_wall"]))
        if res["warnings"]:
            self.warn_lbl.configure(text="⚠  " + "\n⚠  ".join(res["warnings"]))
            self.warn_box.pack(fill="x", padx=12, pady=(6, 0))
        else:
            self.warn_box.pack_forget()

    def _update_checks(self, res, nfail):
        for c in self.check_cards:
            c.frame.destroy()
        self.check_cards = []
        order = sorted(res["checks"], key=lambda c: c[1])          # failed first
        for name, ok, det in order:
            self.check_cards.append(_CheckCard(self, self.check_scroll.inner, name, ok, det))
        n = len(res["checks"])
        self.check_summary.configure(text=("✓  All %d checks passed" % n) if not nfail else
                                     ("✕  %d of %d checks failed" % (nfail, n)),
                                     fg=UI["ok"] if not nfail else UI["bad"])
        self._layout_checks()
        self.check_scroll.to_top()

    def _layout_checks(self):
        for c in self.check_cards:
            c.frame.pack_forget()
            if not (self.failed_only.get() and c.ok):
                c.frame.pack(fill="x", padx=(0, 8), pady=4)

    def _update_report(self, res):
        self.report.configure(state="normal")
        self.report.delete("1.0", "end")
        self.report.insert("1.0", summary_text(res))
        self.report.configure(state="disabled")

    def _update_tab_dots(self, res, nfail):
        state = {k: None for k, _ in TAB_TITLES}
        for name, ok, _ in res["checks"]:
            tab, _h = check_meta(name)
            if not ok:
                state[tab] = "bad"
            elif state[tab] is None:
                state[tab] = "ok"
        if not res["metrics"]["router_feasible"] and state["views"] != "bad":
            state["views"] = "warn"
        state["overview"] = state["checks"] = "bad" if nfail else "ok"
        state["report"] = None
        for k, title in TAB_TITLES:
            text = " %s " % title
            if k == "checks" and nfail:
                text = " Checks (%d failed) " % nfail
            self.nb.tab(self.tab_frames[k], image=self.img[state[k] or "none"], text=text)


def run_gui():
    try:
        _load_tk()
    except ImportError:
        sys.stderr.write("tkinter is not available in this Python; use the command line options.\n")
        return 1
    if sys.platform.startswith("win"):
        try:                                            # crisp text on high-DPI screens
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    gui_matplotlib_style()
    root = tk.Tk()
    root.title("AutoDuct – constraint-driven cooling-duct design")
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    w, h = min(int(sw * 0.9), 1800), min(int(sh * 0.88), 1050)
    root.geometry("%dx%d+%d+%d" % (w, h, max((sw - w) // 2, 0), max((sh - h) // 3, 0)))
    root.minsize(1100, 680)
    AutoDuctApp(root)
    root.mainloop()
    return 0


# =====================================================================================
#  CLI
# =====================================================================================
def main(argv=None):
    if sys.stdout is None:                      # windowed .exe has no console
        sys.stdout = open(os.devnull, "w")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w")
    ap = argparse.ArgumentParser(description="AutoDuct - automated cooling-duct design (ME2091M)")
    ap.add_argument("--selftest", action="store_true", help="run the verification suite")
    ap.add_argument("--scenario", choices=sorted(SCENARIOS), help="run a built-in scenario")
    ap.add_argument("--config", help="JSON file with design parameters")
    ap.add_argument("--out", default="autoduct_out", help="output folder")
    ap.add_argument("--list", action="store_true", help="list scenarios")
    ap.add_argument("--gui", action="store_true", help="start the GUI (default with no arguments)")
    a = ap.parse_args(argv)
    if a.list:
        print("\n".join(sorted(SCENARIOS)))
        return 0
    if a.selftest:
        import matplotlib
        matplotlib.use("Agg")
        return 0 if run_selftest() else 1
    if a.scenario or a.config:
        import matplotlib
        matplotlib.use("Agg")
        cfg = SCENARIOS[a.scenario] if a.scenario else json.load(open(a.config))
        res = generate_duct(cfg)
        print(summary_text(res))
        paths = export_all(res, a.out)
        print("\nFiles written to %s:" % os.path.abspath(a.out))
        for k, v in paths.items():
            if isinstance(v, str):
                print("  ", os.path.basename(v))
        return 0 if res["metrics"]["all_checks_passed"] else 2
    return run_gui()


if __name__ == "__main__":
    sys.exit(main())
