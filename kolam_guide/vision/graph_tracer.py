"""Topological graph-based skeleton tracer with crossing resolution and spline smoothing."""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(slots=True)
class _Edge:
    id: int
    u: int
    v: int
    pts: list[tuple[float, float]]  # ordered from node u -> node v

    @property
    def length(self) -> float:
        return sum(
            math.hypot(self.pts[i + 1][0] - self.pts[i][0], self.pts[i + 1][1] - self.pts[i][1])
            for i in range(len(self.pts) - 1)
        )


def _edge_tangent(edge: _Edge, at_node: int, span: int = 10) -> tuple[float, float]:
    """Return unit vector pointing AWAY from at_node along edge."""
    pts = edge.pts if edge.u == at_node else list(reversed(edge.pts))
    if len(pts) < 2:
        return (1.0, 0.0)
    k = min(len(pts) - 1, span)
    dx = pts[k][0] - pts[0][0]
    dy = pts[k][1] - pts[0][1]
    norm = math.hypot(dx, dy)
    return (dx / norm, dy / norm) if norm > 1e-6 else (1.0, 0.0)


def _chaikin_smooth_preserve_corners(
    pts: list[tuple[float, float]], is_closed: bool, iterations: int = 2
) -> list[tuple[float, float]]:
    """Apply Chaikin corner-cutting only at gentle bends; preserve sharp corners."""
    if len(pts) < 4:
        return pts
    curr = list(pts)
    if is_closed and math.hypot(curr[0][0] - curr[-1][0], curr[0][1] - curr[-1][1]) < 2.0:
        curr = curr[:-1]

    for _ in range(iterations):
        n = len(curr)
        if n < 3:
            break
        nxt: list[tuple[float, float]] = []
        for i in range(n):
            if not is_closed and (i == 0 or i == n - 1):
                nxt.append(curr[i])
                continue
            p_prev = curr[(i - 1) % n]
            p_curr = curr[i]
            p_next = curr[(i + 1) % n]

            v1x, v1y = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
            v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
            n1, n2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            cos_a = (v1x * v2x + v1y * v2y) / (n1 * n2) if (n1 > 1e-4 and n2 > 1e-4) else 1.0

            if cos_a < 0.25:
                # Sharp corner (> ~75 deg turn): keep vertex crisp
                nxt.append(p_curr)
            else:
                q = (0.75 * p_curr[0] + 0.25 * p_next[0], 0.75 * p_curr[1] + 0.25 * p_next[1])
                r = (0.25 * p_curr[0] + 0.75 * p_next[0], 0.25 * p_curr[1] + 0.75 * p_next[1])
                nxt.append(q)
                nxt.append(r)
        curr = nxt

    if is_closed and len(curr) >= 3:
        curr.append(curr[0])
    return curr


def _prune_staircase_pixels(skel_01: np.ndarray) -> np.ndarray:
    """Remove redundant 4-connected L-corner staircase pixels while preserving 8-connectivity."""
    s = (skel_01 > 0).astype(np.uint8)
    for _ in range(4):
        changed = False
        for pass_id in range(4):
            p2 = np.pad(s, 1, mode="constant", constant_values=0)
            n = p2[:-2, 1:-1]
            ne = p2[:-2, 2:]
            e = p2[1:-1, 2:]
            se = p2[2:, 2:]
            so = p2[2:, 1:-1]
            sw = p2[2:, :-2]
            w = p2[1:-1, :-2]
            nw = p2[:-2, :-2]
            if pass_id == 0:
                rem = (s == 1) & (n == 1) & (e == 1) & (so == 0) & (sw == 0) & (w == 0)
            elif pass_id == 1:
                rem = (s == 1) & (e == 1) & (so == 1) & (w == 0) & (nw == 0) & (n == 0)
            elif pass_id == 2:
                rem = (s == 1) & (so == 1) & (w == 1) & (n == 0) & (ne == 0) & (e == 0)
            else:
                rem = (s == 1) & (w == 1) & (n == 1) & (e == 0) & (se == 0) & (so == 0)
            if np.any(rem):
                s[rem] = 0
                changed = True
        if not changed:
            break
    return s


def trace_skeleton_graph(skeleton_255: np.ndarray) -> list[tuple[list[tuple[float, float]], bool]]:
    """Convert a 1-pixel skeleton into smooth, crossing-resolved polylines."""
    skel = _prune_staircase_pixels(skeleton_255)
    h, w = skel.shape
    ys, xs = np.where(skel > 0)
    if len(xs) < 8:
        return []

    pixels = set(zip(xs.tolist(), ys.tolist()))
    offsets = [(-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0)]

    def nbrs(p: tuple[int, int]) -> list[tuple[int, int]]:
        px, py = p
        return [(px + dx, py + dy) for dx, dy in offsets if (px + dx, py + dy) in pixels]

    # 1. Identify junction pixels (deg >= 3) and endpoint pixels (deg == 1)
    deg = {p: len(nbrs(p)) for p in pixels}
    junc_mask = np.zeros((h, w), dtype=np.uint8)
    for p, d in deg.items():
        if d >= 3:
            junc_mask[p[1], p[0]] = 255

    # Dilate slightly to merge adjacent junction pixels into single topological nodes
    junc_mask = cv2.dilate(junc_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
    num_j, j_labels, _, j_centroids = cv2.connectedComponentsWithStats(junc_mask, connectivity=8)

    pixel_to_node: dict[tuple[int, int], int] = {}
    node_pos: dict[int, tuple[float, float]] = {}
    next_nid = 1

    for jid in range(1, num_j):
        cx, cy = float(j_centroids[jid, 0]), float(j_centroids[jid, 1])
        j_pts = list(zip(*np.where(j_labels == jid)[::-1]))  # (x, y)
        has_skel = False
        for jp in j_pts:
            if jp in pixels:
                pixel_to_node[jp] = next_nid
                has_skel = True
        if has_skel:
            node_pos[next_nid] = (cx, cy)
            next_nid += 1

    for p, d in deg.items():
        if d == 1 and p not in pixel_to_node:
            pixel_to_node[p] = next_nid
            node_pos[next_nid] = (float(p[0]), float(p[1]))
            next_nid += 1

    # 2. Extract edges between nodes (and pure closed loops with no junctions/endpoints)
    visited_edges_px: set[tuple[tuple[int, int], tuple[int, int]]] = set()

    def ekey(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
        return (a, b) if a <= b else (b, a)

    edges: list[_Edge] = []
    eid = 1

    # Trace from every node pixel
    for start_px, u_nid in sorted(pixel_to_node.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        for nb in nbrs(start_px):
            if nb in pixel_to_node and pixel_to_node[nb] == u_nid:
                continue
            if ekey(start_px, nb) in visited_edges_px:
                continue

            visited_edges_px.add(ekey(start_px, nb))
            chain: list[tuple[float, float]] = [node_pos[u_nid]]
            prev = start_px
            curr = nb
            v_nid: int | None = None

            while True:
                if curr in pixel_to_node:
                    v_nid = pixel_to_node[curr]
                    chain.append(node_pos[v_nid])
                    break
                chain.append((float(curr[0]), float(curr[1])))
                cands = [n for n in nbrs(curr) if n != prev and ekey(curr, n) not in visited_edges_px]
                if not cands:
                    # Dead end
                    v_nid = next_nid
                    node_pos[v_nid] = (float(curr[0]), float(curr[1]))
                    pixel_to_node[curr] = v_nid
                    next_nid += 1
                    break
                nxt = cands[0]
                visited_edges_px.add(ekey(curr, nxt))
                prev, curr = curr, nxt

            if v_nid is not None and len(chain) >= 2:
                edges.append(_Edge(id=eid, u=u_nid, v=v_nid, pts=chain))
                eid += 1

    # Trace any remaining pure closed loops (no junctions, no endpoints)
    visited_loop_px: set[tuple[int, int]] = set()
    for e in edges:
        for pt in e.pts:
            visited_loop_px.add((int(round(pt[0])), int(round(pt[1]))))
    remaining = [p for p in pixels if p not in visited_loop_px and p not in pixel_to_node]
    rem_set = set(remaining)
    pure_loops: list[list[tuple[float, float]]] = []

    while rem_set:
        start = min(rem_set, key=lambda p: (p[1], p[0]))
        loop_pts = [(float(start[0]), float(start[1]))]
        rem_set.remove(start)
        curr = start
        while True:
            cands = [n for n in nbrs(curr) if n in rem_set]
            if not cands:
                break
            nxt = cands[0]
            rem_set.remove(nxt)
            loop_pts.append((float(nxt[0]), float(nxt[1])))
            curr = nxt
        if len(loop_pts) >= 12:
            loop_pts.append(loop_pts[0])
            pure_loops.append(loop_pts)

    # 3. Prune short dead-end spur edges (< 16 px)
    def build_adj(edge_list: list[_Edge]) -> dict[int, list[_Edge]]:
        adj_map: dict[int, list[_Edge]] = {}
        for ed in edge_list:
            adj_map.setdefault(ed.u, []).append(ed)
            if ed.v != ed.u:
                adj_map.setdefault(ed.v, []).append(ed)
        return adj_map

    changed = True
    while changed:
        changed = False
        adj_map = build_adj(edges)
        kept: list[_Edge] = []
        for ed in edges:
            du = len(adj_map.get(ed.u, []))
            dv = len(adj_map.get(ed.v, []))
            if (du == 1 or dv == 1) and ed.length < 16.0:
                changed = True
                continue
            kept.append(ed)
        edges = kept

    # 4. Bridge nearby degree-1 endpoints (broken chalk lines <= 18px)
    adj_map = build_adj(edges)
    ep_nodes = [nid for nid, elist in adj_map.items() if len(elist) == 1]
    used_ep: set[int] = set()
    for i, n1 in enumerate(ep_nodes):
        if n1 in used_ep:
            continue
        t1 = _edge_tangent(adj_map[n1][0], n1)
        p1 = node_pos[n1]
        best_n2: int | None = None
        best_d = 24.0
        for n2 in ep_nodes[i + 1 :]:
            if n2 in used_ep:
                continue
            p2 = node_pos[n2]
            d = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            if d > best_d or d < 1.0:
                continue
            t2 = _edge_tangent(adj_map[n2][0], n2)
            # Endpoints should point roughly opposite (toward each other)
            if t1[0] * t2[0] + t1[1] * t2[1] < -0.35:
                best_d = d
                best_n2 = n2
        if best_n2 is not None:
            edges.append(_Edge(id=eid, u=n1, v=best_n2, pts=[node_pos[n1], node_pos[best_n2]]))
            eid += 1
            used_ep.add(n1)
            used_ep.add(best_n2)

    # 5. Pair collinear edges at crossings (deg >= 3) to merge into continuous strokes
    adj_map = build_adj(edges)
    edge_by_id = {e.id: e for e in edges}
    paired_next: dict[tuple[int, int], int] = {}  # (node_id, edge_id) -> paired_edge_id

    for nid, elist in adj_map.items():
        if len(elist) == 2 and elist[0].id != elist[1].id:
            paired_next[(nid, elist[0].id)] = elist[1].id
            paired_next[(nid, elist[1].id)] = elist[0].id
        elif len(elist) >= 3:
            tangents = {e.id: _edge_tangent(e, nid, span=14) for e in elist}
            pairs: list[tuple[float, int, int]] = []
            for a_i in range(len(elist)):
                for b_i in range(a_i + 1, len(elist)):
                    e1, e2 = elist[a_i], elist[b_i]
                    if e1.id == e2.id:
                        continue
                    ta, tb = tangents[e1.id], tangents[e2.id]
                    dot = ta[0] * tb[0] + ta[1] * tb[1]
                    if dot < -0.35:  # Straight-through continuation (>110 deg)
                        pairs.append((dot, e1.id, e2.id))
            pairs.sort(key=lambda x: x[0])
            used_at_node: set[int] = set()
            for _dot, id1, id2 in pairs:
                if id1 not in used_at_node and id2 not in used_at_node:
                    paired_next[(nid, id1)] = id2
                    paired_next[(nid, id2)] = id1
                    used_at_node.add(id1)
                    used_at_node.add(id2)

    # Walk edge chains into final polylines
    visited_eids: set[int] = set()
    raw_polylines: list[tuple[list[tuple[float, float]], bool]] = []

    def walk_chain(start_eid: int) -> list[tuple[float, float]]:
        e0 = edge_by_id[start_eid]
        visited_eids.add(start_eid)
        # Walk backwards from e0.u as far as possible first
        back_edges: list[tuple[int, bool]] = []  # (eid, forward_u_to_v)
        curr_eid = start_eid
        curr_node = e0.u
        while (curr_node, curr_eid) in paired_next:
            nxt_eid = paired_next[(curr_node, curr_eid)]
            if nxt_eid in visited_eids:
                break
            visited_eids.add(nxt_eid)
            ne = edge_by_id[nxt_eid]
            # We entered ne at curr_node, so going away from e0 means going to the other end
            forward = ne.v == curr_node  # if ne.v == curr_node, reversed(ne) goes u->v? Wait: we prepend later
            back_edges.append((nxt_eid, ne.v == curr_node))
            curr_node = ne.u if ne.v == curr_node else ne.v

        chain_pts: list[tuple[float, float]] = []
        for beid, fwd in reversed(back_edges):
            be = edge_by_id[beid]
            pts = be.pts if fwd else list(reversed(be.pts))
            chain_pts.extend(pts[:-1] if chain_pts else pts)

        # Append e0 (u -> v)
        chain_pts.extend(e0.pts[1:] if chain_pts else e0.pts)

        # Walk forwards from e0.v
        curr_eid = start_eid
        curr_node = e0.v
        while (curr_node, curr_eid) in paired_next:
            nxt_eid = paired_next[(curr_node, curr_eid)]
            if nxt_eid in visited_eids:
                break
            visited_eids.add(nxt_eid)
            ne = edge_by_id[nxt_eid]
            pts = ne.pts if ne.u == curr_node else list(reversed(ne.pts))
            chain_pts.extend(pts[1:])
            curr_node = ne.v if ne.u == curr_node else ne.u

        return chain_pts

    # Start from unpaired endpoints first so open paths trace end-to-end
    def _is_closed_polyline(pts: list[tuple[float, float]]) -> bool:
        if len(pts) < 6:
            return False
        end_gap = math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1])
        if end_gap > 12.0:
            return False
        total_len = sum(
            math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
            for i in range(len(pts) - 1)
        )
        return total_len >= 45.0

    for e in sorted(edges, key=lambda x: -x.length):
        if e.id not in visited_eids and ((e.u, e.id) not in paired_next or (e.v, e.id) not in paired_next):
            pts = walk_chain(e.id)
            if len(pts) >= 2:
                raw_polylines.append((pts, _is_closed_polyline(pts)))

    # Remaining closed loops
    for e in sorted(edges, key=lambda x: -x.length):
        if e.id not in visited_eids:
            pts = walk_chain(e.id)
            if len(pts) >= 2:
                raw_polylines.append((pts, _is_closed_polyline(pts)))

    for lp in pure_loops:
        raw_polylines.append((lp, True))

    # 6. Simplify & apply corner-preserving Chaikin smoothing
    out: list[tuple[list[tuple[float, float]], bool]] = []
    for pts, is_closed in raw_polylines:
        pts_np = np.array(pts, dtype=np.float32).reshape(-1, 1, 2)
        approx = cv2.approxPolyDP(pts_np, epsilon=1.4, closed=is_closed)
        simp = [(float(p[0][0]), float(p[0][1])) for p in approx]
        if is_closed and len(simp) >= 3:
            simp.append(simp[0])
        smoothed = _chaikin_smooth_preserve_corners(simp, is_closed=is_closed, iterations=2)
        if len(smoothed) >= 2:
            out.append((smoothed, is_closed))
    return out
