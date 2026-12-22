"""
mufasa.pose3d.scene_models
==========================

Patch 122kv: models in the 3-D viewer.

* :class:`SceneMesh` — a static mesh (``.obj``, ``.stl`` ASCII or binary,
  ``.ply`` ASCII or binary little-endian) placed in the volume: an arena,
  a nest, objects. It has its own scale (e.g. 1000 for a mesh in metres),
  rotation about the vertical and offset.
* :class:`PosedRig` — a body-model rig (``.rig.npz`` from the Body model
  tab, or the built-in virtual rodent) posed to the 3-D markers of each
  frame. It shares the 3-D labels' names with the rig's label points (the
  rat's labels for the virtual rodent). The fit is a least-squares fit of
  heading, position and the rig's posture values within their limits. The
  rig is scaled to the animal's size, which is the back's length seen from
  above against the model, as in :func:`mufasa.bodymodel.fit.scale_from_pose3d`.
  Each frame starts from the nearest frame already fitted.

Both give world vertices and faces for a frame; the viewer draws them.
:func:`model_from_spec` and ``spec()`` turn models into plain values (a
saved camera animation renders with them).

No Qt here.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

STYLES = ("solid", "transparent", "wireframe", "points")
MESH_SUFFIXES = (".obj", ".stl", ".ply")
MAX_FACES = 20000                     # drawn with QPainter: larger meshes are simplified


# --------------------------------------------------------------------------- #
# mesh files
# --------------------------------------------------------------------------- #
def load_mesh(path) -> tuple[np.ndarray, np.ndarray]:
    """(V (n, 3) float, F (m, 3) int) from an OBJ, STL or PLY file; polygons are fanned into
    triangles."""
    path = Path(path)
    suf = path.suffix.lower()
    if suf == ".obj":
        return _load_obj(path)
    if suf == ".stl":
        return _load_stl(path)
    if suf == ".ply":
        return _load_ply(path)
    raise ValueError(f"{path.name}: unknown mesh format (use .obj, .stl or .ply)")


def _fan(poly):
    return [(poly[0], poly[k], poly[k + 1]) for k in range(1, len(poly) - 1)]


def _load_obj(path):
    V, F = [], []
    for line in path.read_text(errors="replace").splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "v" and len(t) >= 4:
            V.append([float(t[1]), float(t[2]), float(t[3])])
        elif t[0] == "f" and len(t) >= 4:
            idx = []
            for s in t[1:]:
                i = int(s.split("/")[0])
                idx.append(i - 1 if i > 0 else len(V) + i)
            F.extend(_fan(idx))
    if not V or not F:
        raise ValueError(f"{path.name}: no vertices or faces")
    return np.array(V, float), np.array(F, int)


def _load_stl(path):
    b = path.read_bytes()
    n = struct.unpack_from("<I", b, 80)[0] if len(b) >= 84 else -1
    if n >= 0 and len(b) == 84 + 50 * n:                         # binary
        rec = np.frombuffer(b, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                            count=n, offset=84)
        P = rec["v"].reshape(-1, 3).astype(float)
    else:                                                       # ASCII
        P = np.array([[float(x) for x in ln.split()[1:4]] for ln in b.decode(errors="replace").splitlines()
                      if ln.strip().startswith("vertex")], float)
    if not len(P):
        raise ValueError(f"{path.name}: no triangles")
    # STL repeats vertices per triangle: merge identical ones
    V, inv = np.unique(P, axis=0, return_inverse=True)
    return V, inv.ravel().reshape(-1, 3)


def _load_ply(path):
    b = path.read_bytes()
    end = b.find(b"end_header")
    if not b.startswith(b"ply") or end < 0:
        raise ValueError(f"{path.name}: not a PLY file")
    header = b[:end].decode(errors="replace").splitlines()
    body = b[b.index(b"\n", end) + 1:]
    fmt = next(ln.split()[1] for ln in header if ln.startswith("format"))
    elements, cur = [], None
    for ln in header:
        t = ln.split()
        if t[:1] == ["element"]:
            cur = {"name": t[1], "n": int(t[2]), "props": []}
            elements.append(cur)
        elif t[:1] == ["property"] and cur is not None:
            cur["props"].append(t[1:])
    types = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4",
             "float": "f4", "double": "f8", "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2",
             "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8"}
    V, F = None, []
    if fmt == "ascii":
        lines = iter(body.decode(errors="replace").split("\n"))
        for el in elements:
            rows = [next(lines).split() for _ in range(el["n"])]
            if el["name"] == "vertex":
                names = [p[-1] for p in el["props"]]
                ix = [names.index(a) for a in "xyz"]
                V = np.array([[float(r[i]) for i in ix] for r in rows], float)
            elif el["name"] == "face":
                for r in rows:
                    k = int(r[0])
                    F.extend(_fan([int(x) for x in r[1:1 + k]]))
    elif fmt == "binary_little_endian":
        o = 0
        for el in elements:
            if all(p[0] != "list" for p in el["props"]):
                dt = np.dtype([(p[-1], "<" + types[p[0]]) for p in el["props"]])
                arr = np.frombuffer(body, dt, el["n"], o)
                o += dt.itemsize * el["n"]
                if el["name"] == "vertex":
                    V = np.c_[arr["x"], arr["y"], arr["z"]].astype(float)
            else:                                                # faces: one list property
                (_, ct, it, _name), = [p for p in el["props"] if p[0] == "list"]
                cs, isz = np.dtype(types[ct]).itemsize, np.dtype(types[it]).itemsize
                for _ in range(el["n"]):
                    k = int(np.frombuffer(body, "<" + types[ct], 1, o)[0])
                    o += cs
                    F.extend(_fan(np.frombuffer(body, "<" + types[it], k, o).astype(int).tolist()))
                    o += isz * k
    else:
        raise ValueError(f"{path.name}: PLY format {fmt} is not supported (ASCII or binary little-endian)")
    if V is None or not F:
        raise ValueError(f"{path.name}: no vertices or faces")
    return V, np.array(F, int)


def simplify(V, F, max_faces: int = MAX_FACES):
    """Vertex clustering until at most ``max_faces`` faces remain."""
    if len(F) <= max_faces:
        return V, F
    from mufasa.bodymodel.rodent_rig import decimate
    W = np.ones((len(V), 1))
    cell = float(np.ptp(V, axis=0).max()) / 200
    while True:
        Vd, Fd, _ = decimate(V, F, W, cell)
        if len(Fd) <= max_faces:
            return Vd, Fd
        cell *= 1.3


# --------------------------------------------------------------------------- #
# models
# --------------------------------------------------------------------------- #
@dataclass
class ModelLook:
    style: str = "transparent"          # STYLES
    opacity: float = 0.55
    color: str = "#d9cfc4"
    visible: bool = True


@dataclass
class SceneMesh:
    """A static mesh in the volume."""
    path: str
    V: np.ndarray
    F: np.ndarray
    scale: float = 1.0
    rot_z_deg: float = 0.0
    offset: tuple = (0.0, 0.0, 0.0)
    look: ModelLook = field(default_factory=lambda: ModelLook(style="solid", opacity=1.0, color="#9aa4ae"))
    kind = "mesh"

    @classmethod
    def load(cls, path, **kw) -> SceneMesh:
        V, F = simplify(*load_mesh(path))
        return cls(str(path), V, F, **kw)

    @property
    def name(self) -> str:
        return Path(self.path).name

    def faces(self):
        return self.F

    def world(self, frame: int | None = None) -> np.ndarray:
        a = math.radians(self.rot_z_deg)
        R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
        return (self.scale * self.V) @ R.T + np.asarray(self.offset, float)

    def info(self, frame: int | None = None) -> str:
        return f"{len(self.V):,} vertices, {len(self.F):,} faces"

    def spec(self) -> dict:
        return {"kind": "mesh", "path": self.path, "scale": self.scale, "rot_z_deg": self.rot_z_deg,
                "offset": list(self.offset), "look": vars(self.look).copy()}


class PoseCache:
    """Patch 122lb: a posed rig's frames — {frame: (parameters, marker RMS mm)} — safe to share
    between the viewer and the background fit thread (122ky), which writes into it while the
    viewer reads. A lock around every access, and the frames kept sorted, so the nearest posed
    frame is a binary search, not a scan of every frame on every paint. Reads like a dict."""

    def __init__(self) -> None:
        import threading
        self._lock = threading.Lock()
        self._d: dict[int, tuple[np.ndarray, float]] = {}
        self._keys: list[int] = []                 # sorted

    def __contains__(self, frame) -> bool:
        with self._lock:
            return int(frame) in self._d

    def __getitem__(self, frame):
        with self._lock:
            return self._d[int(frame)]

    def get(self, frame, default=None):
        with self._lock:
            return self._d.get(int(frame), default)

    def __setitem__(self, frame, value) -> None:
        self.update({int(frame): value})

    def update(self, items) -> None:
        import bisect
        items = dict(items)
        with self._lock:
            for f, v in items.items():
                f = int(f)
                if f not in self._d:
                    bisect.insort(self._keys, f)
                self._d[f] = v

    def clear(self) -> None:
        with self._lock:
            self._d.clear()
            self._keys.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._d)

    def __iter__(self):
        with self._lock:
            return iter(list(self._keys))          # a snapshot: safe while the other thread writes

    def keys(self) -> list[int]:
        with self._lock:
            return list(self._keys)

    def nearest(self, frame: int, within: int) -> int | None:
        """The posed frame nearest ``frame``, at most ``within`` away (ties: the earlier one)."""
        import bisect
        frame = int(frame)
        with self._lock:
            k = bisect.bisect_left(self._keys, frame)
            best = None
            for j in (k - 1, k):
                if 0 <= j < len(self._keys):
                    d = abs(self._keys[j] - frame)
                    if d <= within and (best is None or d < abs(best - frame)):
                        best = self._keys[j]
            return best


class PosedRig:
    """A body-model rig posed to the 3-D markers, frame by frame."""
    kind = "rig"

    def __init__(self, rig_path, pose, *, builtin: str | None = None, look: ModelLook | None = None,
                 size: float | None = None, own_labels: bool = True) -> None:
        # own_labels (122my): the back's labels where this rat has them; False: where the rig's profile puts them
        from mufasa.bodymodel.fit import Markers, Rig
        self.path, self.builtin = str(rig_path), builtin
        self.rig = Rig(rig_path)
        self.mk = Markers.build(self.rig, None)
        self.pose = pose
        self.look = look or ModelLook()
        rest = self.mk.positions(self.rig, self.rig.skinning_matrices(_neutral()))
        self.names = [n for n in pose.names if n in rest]
        if len(self.names) < 3:
            raise ValueError(f"{Path(rig_path).name}: needs at least three of the 3-D markers on the model "
                             f"(the model has {', '.join(sorted(rest))})")
        self._col = [pose.names.index(n) for n in self.names]
        self._rest = np.array([rest[n] for n in self.names])
        self.posture = list(self.rig.posture)
        self.own_labels = bool(own_labels)
        self.prior_centre = dict(self.rig.prior_centre)
        self.size = float(size) if size else self._estimate_size(rest)
        self._cache = PoseCache()                 # 122lb: shared with the background fit thread
        self._trust = None                        # 122mz
        self._to_the_labels()                     # 122my
        self.weight = np.where(np.isin(self.names, BACK_LABELS) & self._on_skin, BACK_WEIGHT, 1.0)
        self.good_mm = 12.0                    # a start within this marker error ends the search
        # 122le: the mesh stays above the floor; marker heights within the body's range
        from mufasa.pose3d.rig_floor import floor_probes, target_z_range
        self._probes = floor_probes(self.rig)
        self._zlo, self._zhi = target_z_range(self.names, self.size)
        # 122lh: legs that bend by the model's joints (virtual rodent), to a gait file's paws
        from mufasa.pose3d.leg_ik import Limbs
        self.limbs = Limbs.for_rig(self.rig)
        self.bend_legs = True                     # False: the legs stay tucked, as before 122lh
        self.gait = None
        self._targets = None
        self._legs: dict = {}

    @property
    def name(self) -> str:
        return self.builtin or Path(self.path).name.removesuffix(".rig.npz")

    # -- size ------------------------------------------------------------- #
    def _estimate_size(self, rest) -> float:
        """The animal against the rig. The virtual rodent: the length of the rat's back
        (122my; :data:`LABEL_SPAN_MM`), or, without its labels (122lh), as the gait analysis measures it
        (nose to tail base, :func:`mufasa.pose3d.gait.animal_size`), so the hips and shoulders it
        poses are where the gait put the paws for; with the spine's stretch (122lg) the markers fit
        as well at that size (K7: 26.5 mm at 1.17×, 26.0 at the back path's 1.44×). Other rigs, or
        without those labels: the back's path."""
        prof = getattr(self.rig, "profile", None) or {}
        names = set(self.pose.names)
        if "virtual rodent" in str(prof.get("name", "")) and "back_V2" in names \
                and names & {"head_nose", "head_back"}:
            span = self._label_span()                              # 122my
            if span is not None:
                return span.sum() / LABEL_SPAN_MM
            from mufasa.pose3d.gait import BodyPhysics, animal_size
            s = animal_size(BodyPhysics.virtual_rodent(), self.pose.names, self.pose.xyz)
            if np.isfinite(s) and s > 0:
                return float(s)
        from mufasa.bodymodel.fit import BACK_CHAIN
        X = self.pose.xyz
        chain = [n for n in BACK_CHAIN if n in self.names]
        if len(chain) >= 3:
            ix = [self.pose.names.index(n) for n in chain]
            path = sum(np.linalg.norm((X[:, b, :2] - X[:, a, :2]), axis=1) for a, b in zip(ix[:-1], ix[1:]))
            hz = X[:, ix[0], 2]
            low = np.isfinite(path) & np.isfinite(hz) & (hz <= np.nanmedian(hz))
            model = sum(float(np.linalg.norm((rest[b] - rest[a])[:2])) for a, b in zip(chain[:-1], chain[1:]))
            if low.sum() >= 5 and model > 0:
                return float(np.median(path[low]) / model)
        # otherwise: the median ratio of all marker distances to the model's
        D = X[:, self._col]
        i, j = np.triu_indices(len(self.names), 1)
        d = np.linalg.norm(D[:, i] - D[:, j], axis=2)
        dm = np.linalg.norm(self._rest[i] - self._rest[j], axis=1)
        r = d / np.maximum(dm, 1e-9)
        return float(np.nanmedian(r)) if np.isfinite(r).any() else 1.0

    def _label_span(self) -> np.ndarray | None:
        """The rat's own spacing of :data:`BACK_LABELS` (mm, tail end to head): medians over the frames with the
        shoulders low (122my). None without all of them."""
        if not self.own_labels or any(n not in self.pose.names for n in BACK_LABELS):
            return None
        X = self.pose.xyz[:, [self.pose.names.index(n) for n in BACK_LABELS]]
        z = X[:, BACK_LABELS.index("back_T4"), 2]
        ok = np.isfinite(X).all((1, 2))
        low = ok & (z < 80)
        if low.sum() < 20:
            low = ok & (z <= np.nanmedian(z)) if ok.any() else ok
        if low.sum() < 5:
            return None
        return np.median(np.linalg.norm(np.diff(X[low], axis=1), axis=2), axis=0)

    def _to_the_labels(self) -> None:
        """122my: the virtual rodent's back as long as this rat's labels say, each back label a point on its
        skin. The model's back (crown to tail base) is about a third shorter than the labels of a rat of its
        weight, so its spine starts from the length that fits (``stretch``'s middle) and changes about that;
        the labels are then laid along the back's midline at the rat's own spacing."""
        self._on_skin = False
        prof = getattr(self.rig, "profile", None) or {}
        span = self._label_span() if "virtual rodent" in str(prof.get("name", "")) else None
        st = next((p for p in self.posture if p[0] == "stretch"), None)
        if span is None or st is None or not np.isfinite(span).all() or span.sum() <= 0:
            return
        want = float(span.sum()) / self.size
        line = lambda k: _dorsal_line(self.rig, k)  # noqa: E731
        ks = np.arange(-0.3, 1.21, 0.1)
        arc = np.array([line(k)[1][-1] for k in ks])
        k0 = float(np.interp(want, arc, ks)) if np.all(np.diff(arc) > 0) else 0.0
        ids, s = line(k0)
        at = s[-1] * (1 - np.r_[0, np.cumsum(span)] / span.sum())          # from the crown; tail end first
        for n, a in zip(BACK_LABELS, at, strict=True):
            if n in self.names:
                self.mk.spec[n] = ("vert", [int(i) for i in ids[int(np.argmin(np.abs(s - a)))]])
        self.posture = [(p[0], k0 + st[1], k0 + st[2]) if p[0] == "stretch" else p for p in self.posture]
        self.prior_centre["stretch"] = k0
        self._on_skin = True
        rest = self.mk.positions(self.rig, self.rig.skinning_matrices({**_neutral(), "stretch": k0}))
        self._rest = np.array([rest[n] for n in self.names])

    # -- fit -------------------------------------------------------------- #
    def _x2p(self, x):
        p = _neutral()
        for v, (n, _lo, _hi) in zip(x[4:], self.posture):
            p[n] = float(v)
        return p, x[0], x[1], x[2], x[3]

    def _markers_world(self, x):
        p, phi, tx, ty, tz = self._x2p(x)
        G = self.rig.skinning_matrices(p)
        pos = self.mk.positions(self.rig, G)
        P = self.size * np.array([pos[n] for n in self.names])
        return _yaw(P, phi) + np.array([tx, ty, tz]), G, p

    def _probe_z(self, G, p, tz, every: bool = False):
        """122le: heights (mm) of the floor probes (:func:`mufasa.pose3d.rig_floor.floor_probes`),
        or of every trunk vertex of the drawn mesh."""
        from mufasa.bodymodel.fit import Rig
        from mufasa.pose3d.rig_floor import belly_give, trunk_vertices
        pr = trunk_vertices(self.rig) if every else self._probes
        V = Rig.lbs(G, self.rig.verts(p, True)[pr], self.rig.Wd[pr])
        return self.size * (V[:, 2] + belly_give(self.rig, pr)) + tz        # 122my: a soft belly

    def _initial(self, Y, ok):
        """Heading and position from a 2-D Procrustes of the rest markers onto the data."""
        A, B = self.size * self._rest[ok, :2], Y[ok, :2]
        a0, b0 = A.mean(0), B.mean(0)
        H = (A - a0).T @ (B - b0)
        phi = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        t = b0 - _yaw(np.r_[a0, 0.0][None], phi)[0, :2]
        return np.r_[phi, t, 0.0, [self.prior_centre.get("stretch", 0.0) if p[0] == "stretch" else 0.0
                                   for p in self.posture]]

    def fit_frame(self, frame: int):
        """(parameters, marker RMS mm) for a frame, or None without enough markers."""
        frame = int(frame)
        hit = self._cache.get(frame)
        if hit is not None:
            return hit
        i = self.pose.row(frame)
        if i is None:
            return None
        from mufasa.pose3d.rig_floor import clip_targets, floor_residual
        Y = clip_targets(self.pose.xyz[i, self._col], self._zlo, self._zhi)
        ok = np.isfinite(Y).all(1)
        w = self.trust(i) * ok                                       # 122mz: by its probability
        ok = w > 0
        if (w >= 0.5).sum() < 3:
            return None
        from scipy.optimize import least_squares
        lo = np.r_[-np.inf, -np.inf, -np.inf, -60.0, [p[1] for p in self.posture]]
        hi = np.r_[np.inf, np.inf, np.inf, 60.0, [p[2] for p in self.posture]]
        half = np.array([(p[2] - p[1]) / 2 or 1.0 for p in self.posture])
        mid = np.array([self.prior_centre.get(p[0], (p[1] + p[2]) / 2) for p in self.posture])

        def res(x):
            P, G, p = self._markers_world(x)
            r = ((P[ok] - Y[ok]) * (self.weight * w)[ok, None] / 4.0).ravel()                      # 4 mm
            fl = floor_residual(self._probe_z(G, p, x[3]))           # 122le: not under the floor
            return np.r_[r, 0.3 * (x[4:] - mid) / half, x[3] / 30.0, fl]
        nf = self._cache.nearest(frame, 30)
        x0 = self._initial(Y, ok)
        flip = np.r_[math.pi, 0, 0, 0, [0] * len(self.posture)]
        rear = np.zeros_like(x0)
        if "rear" in [q[0] for q in self.posture]:
            rear[4 + [q[0] for q in self.posture].index("rear")] = 45.0
        cold = [x0, x0 + flip, x0 + rear, x0 + flip + rear]          # both headings, flat or rearing
        curl = curled_start(self.posture)                            # 122my: or curled
        if curl.any():
            cold += [x0 + curl, x0 + flip + curl]
        nb = self._cache.get(nf) if nf is not None else None
        near = nb is not None
        starts = ([nb[0].copy()] if near else []) + cold
        best = None
        nb_rms = nb[1] if near else np.inf
        for k, s0 in enumerate(starts):
            s0 = np.clip(s0, lo + 1e-9, hi - 1e-9)
            r = least_squares(res, s0, bounds=(lo, hi), max_nfev=25 if (near and k == 0) else 40, x_scale="jac")
            if best is None or r.cost < best.cost:
                best = r
            P, _, _ = self._markers_world(best.x)
            err = float(np.sqrt(np.mean(np.sum((P[ok] - Y[ok]) ** 2, 1))))
            # good enough: stop early (from a neighbour: unless clearly worse than the neighbour)
            if err < self.good_mm or (near and k == 0 and err < max(2 * nb_rms, 25.0)):
                break
        x = best.x.copy()
        from mufasa.pose3d.rig_floor import lift
        P, G, p = self._markers_world(x)
        x[3] += lift(self._probe_z(G, p, x[3], every=True))     # 122le: the trunk on the floor
        P, _, _ = self._markers_world(x)
        rms = float(np.sqrt(np.mean(np.sum((P[ok] - Y[ok]) ** 2, 1))))
        x[0] = (x[0] + math.pi) % (2 * math.pi) - math.pi
        self._cache[frame] = (x, rms)
        return (x, rms)

    def trust(self, rows) -> np.ndarray:
        """122mz: how much each label counts (0–1), from its probability."""
        from mufasa.pose3d.model_fill import pose_trust
        if self._trust is None:
            t = pose_trust(self.pose)
            self._trust = np.ones(np.shape(self.pose.xyz)[:2]) if t is None else t
        return self._trust[rows][..., self._col]

    def refit_held(self, frames, x0, centre, hold: float, *, device: str = "auto", trust=None) -> np.ndarray:
        """122mz: ``frames`` (their fits ``x0``) solved again, the posture pulled to ``centre`` (N, posture) by
        ``hold`` (the usual pull to rest is 0.3): what no trusted label shows stays as before and after."""
        from mufasa.pose3d import rig_batch
        from mufasa.pose3d.rig_floor import clip_targets, floor_residual
        rows = np.array([self.pose.row(int(f)) for f in frames])
        Y = clip_targets(self.pose.xyz[rows][:, self._col], self._zlo, self._zhi)
        w = (self.trust(rows) if trust is None else trust) * np.isfinite(Y).all(2)
        s0 = np.array(x0, float)
        s0[:, 4:] = centre
        if rig_batch.available():
            return rig_batch.RigProblem(self, device).solve_held(s0, Y, w, centre, hold)
        from scipy.optimize import least_squares
        lo = np.r_[-np.inf, -np.inf, -np.inf, -60.0, [p[1] for p in self.posture]]
        hi = np.r_[np.inf, np.inf, np.inf, 60.0, [p[2] for p in self.posture]]
        half = np.array([(p[2] - p[1]) / 2 or 1.0 for p in self.posture])
        out = []
        for x, y, v, c in zip(s0, np.nan_to_num(Y), w, centre, strict=True):
            def res(q, y=y, v=v, c=c):
                P, G, p = self._markers_world(q)
                return np.r_[((P - y) * (self.weight * v)[:, None] / 4.0).ravel(), hold * (q[4:] - c) / half,
                             q[3] / 30.0, floor_residual(self._probe_z(G, p, q[3]))]
            out.append(least_squares(res, np.clip(x, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), max_nfev=25,
                                     x_scale="jac").x)
        return np.array(out)

    def fit_frames(self, frames, *, device: str = "auto", progress=None, stop=None) -> int:
        """Patch 122ky: pose many frames at once — batched in PyTorch (on a CUDA GPU when there is
        one) — into the same cache :meth:`fit_frame` uses; frame by frame without PyTorch.
        Returns the number of frames posed."""
        todo = [int(f) for f in frames if int(f) not in self._cache]
        if not todo:
            return 0
        from mufasa.pose3d import rig_batch
        if rig_batch.available():
            res = rig_batch.fit_rig_frames(self, todo, device=device, progress=progress, stop=stop)
            self._cache.update(res)
            return len(res)
        n = 0
        for k, f in enumerate(todo):
            if stop is not None and stop():
                break
            n += self.fit_frame(f) is not None
            if progress is not None and k % 20 == 0:
                progress(k + 1, len(todo))
        return n

    def cached(self, frame: int) -> bool:
        return int(frame) in self._cache

    def nearest_cached(self, frame: int, within: int = 15) -> int | None:
        return self._cache.nearest(frame, within)

    def faces(self):
        return self.rig.Fd

    def set_gait(self, overlay) -> None:
        """122lh: the legs follow this gait file's paws (a :class:`GaitOverlay`; None: paws planted
        under the body)."""
        if overlay is self.gait:
            return
        self.gait = overlay
        if overlay is not None and self.limbs is not None:
            from mufasa.pose3d.leg_ik import GaitTargets
            self._targets = GaitTargets(overlay.df, size=self.size)
        else:
            self._targets = None
        self._legs = {}

    LEG_BLOCK = 32                                # frames whose legs are solved together

    def legs(self, frame: int) -> dict | None:
        """122lh: the legs' joint angles for a frame ({paw: radians, in :attr:`leg_names` order});
        None for a rig without legs to bend or a frame not posed. Solved with the posed frames
        after it, a block at a time."""
        if self.limbs is None or not self.bend_legs:
            return None
        frame = int(frame)
        if frame not in self._legs:
            if self.fit_frame(frame) is None:
                return None
            block = [frame] + [f for f in range(frame + 1, frame + self.LEG_BLOCK)
                               if f not in self._legs and self.cached(f) and self.fit_frame(f) is not None]
            self.solve_legs(block)
        hit = self._legs.get(frame)
        return None if hit is None else hit[0]

    def solve_legs(self, frames) -> int:
        """122lh: solve the legs of posed ``frames`` together (cached); returns how many."""
        if self.limbs is None:
            return 0
        store, tg = self._legs, self._targets        # a gait file swapped meanwhile starts a new store
        rows = [(int(f), self.fit_frame(f)) for f in frames]
        rows = [(f, h) for f, h in rows if h is not None]
        if not rows:
            return 0
        Gs, phi, t = [], [], []
        for _f, h in rows:
            p, ph, tx, ty, tz = self._x2p(h[0])
            Gs.append(self.rig.skinning_matrices(p))
            phi.append(ph)
            t.append((tx, ty, tz))
        targets = [tg.at(f) if tg is not None else {} for f, _ in rows]
        q, err, modes = self.limbs.solve(np.array(Gs), (np.array(phi), np.array(t), self.size), targets,
                                         frames=[f for f, _ in rows])
        for k, (f, _) in enumerate(rows):
            store[f] = ({p: q[p][k] for p in q}, {p: float(err[p][k]) for p in q}, {p: modes[p][k] for p in q})
        return len(rows)

    def leg_info(self, frame: int) -> dict | None:
        """{paw: (mode, residual mm)} of the legs' last solve for a frame."""
        hit = self._legs.get(int(frame))
        return None if hit is None else {p: (hit[2].get(p, "plant"), hit[1][p]) for p in hit[0]}

    @property
    def leg_names(self) -> dict:
        """{paw: the model's joint names}, the order :meth:`legs` gives angles in."""
        return {} if self.limbs is None else {p: leg.names for p, leg in self.limbs.legs.items()}

    def world(self, frame: int | None = None) -> np.ndarray | None:
        f = self.fit_frame(frame) if frame is not None else None
        if f is None:
            return None
        x = f[0]
        p, phi, tx, ty, tz = self._x2p(x)
        from mufasa.bodymodel.fit import Rig
        G = self.rig.skinning_matrices(p)
        q = self.legs(frame)
        if q is not None:
            G = self.limbs.apply(G, q)                       # 122lh: the legs bent
        V = Rig.lbs(G, self.rig.verts(p, True), self.rig.Wd)
        from mufasa.pose3d.rig_floor import rest_on_floor
        return rest_on_floor(_yaw(self.size * V, phi) + np.array([tx, ty, tz]))   # 122le: limbs on the floor

    def info(self, frame: int | None = None) -> str:
        f = self.fit_frame(frame) if frame is not None else None
        s = f"{len(self.names)} markers, size {self.size:.2f}x the model"
        if f is not None:
            s += f", marker error {f[1]:.1f} mm"
            li = self.leg_info(frame)
            if li:                                         # 122lh: what the legs are doing
                words = {"stance": "on the floor", "swing": "stepping", "plant": "planted", "free": "off the floor"}
                s += " · legs: " + ", ".join(f"{p} {words.get(md, md)}"
                                             + (f" ({e:.0f} mm off)" if md in ("stance", "swing") and e >= 5 else "")
                                             for p, (md, e) in li.items())
        return s

    def spec(self) -> dict:
        return {"kind": "rig", "path": self.path, "builtin": self.builtin, "size": self.size,
                "look": vars(self.look).copy()}


# 122my: the back's labels, tail end to head, and their length along the back of a rat of the model's size:
# 72 recordings of weighed rats (355–463 g) on TactileArena's runway, spread 6 %
BACK_LABELS = ["back_V2", "back_L6", "back_L2", "back_T8", "back_T4", "head_back"]
LABEL_SPAN_MM = 188.5
BACK_WEIGHT = 2.0             # the back's labels against the others in the fit


def curled_start(posture) -> np.ndarray:
    """122my: what to add to a flat start for a hunched one: the loin and the thorax half-way flexed (zero for
    a rig whose thorax does not bend)."""
    names = [p[0] for p in posture]
    out = np.zeros(4 + len(names))
    if "tho_pitch" in names and "stretch" in names:
        out[4 + names.index("lum_pitch")], out[4 + names.index("tho_pitch")] = 7.0, 12.0
    return out


def _dorsal_line(rig, stretch: float = 0.0, step: float = 2.0) -> tuple[list, np.ndarray]:
    """The skin's midline over the back, crown to tail base, at rest with the spine ``stretch``ed: per point the
    skin vertices there (the nearest few to the midline's top), and its arc length from the crown (model mm)."""
    p = {**_neutral(), "stretch": float(stretch)}
    from itertools import combinations_with_replacement
    V = rig.lbs(rig.skinning_matrices(p), rig.V, rig.W)
    m = rig.profile["markers"]["head_back"]
    y0 = V[[int(i) for i in m[1]], 1].mean() if m[0] == "vert" else V[:, 1].min()
    G = rig.skinning_matrices(p)
    t = rig.ix["Tail1"]
    y1 = float((G[t] @ np.r_[rig.tails[t], 1.0])[1])
    limbs = [rig.ix[b] for b in rig.names if b.endswith((".L", ".R"))]
    mid = np.flatnonzero((np.abs(V[:, 0]) < 6) & (rig.W[:, limbs].sum(1) < 0.5))
    mid = mid[[rig.V[i, 2] > 0.7 * rig.V[mid[np.abs(rig.V[mid, 1] - rig.V[i, 1]) < 6], 2].max() for i in mid]]   # the back
    ids, ys, zs = [], [], []
    for y in np.arange(y0, y1 + step, step):
        near = mid[np.abs(V[mid, 1] - y) < 8]
        if not len(near):
            continue
        top = mid[np.abs(V[mid, 1] - y) < 20]
        top = top[V[top, 2] > V[near, 2].max() - 6]
        c = top[np.argsort(np.abs(V[top, 0]) + np.abs(V[top, 1] - y))[:9]]   # skin points whose middle is there
        ids.append(min((list(q) for q in combinations_with_replacement(c, 4)),
                       key=lambda q: abs(V[q, 1].mean() - y) + 0.5 * abs(V[q, 0].mean())))
        ys.append(y)
        zs.append(V[near, 2].max())
    from scipy.ndimage import gaussian_filter1d
    z = gaussian_filter1d(np.array(zs), 4.0, mode="nearest")               # vertex steps are not the back's length
    return ids, np.r_[0, np.cumsum(np.hypot(np.diff(ys), np.diff(z)))]


def _neutral() -> dict:
    from mufasa.bodymodel.fit import neutral
    return neutral()


def _yaw(P, phi):
    c, s = math.cos(phi), math.sin(phi)
    return np.c_[c * P[:, 0] - s * P[:, 1], s * P[:, 0] + c * P[:, 1], P[:, 2]]


def builtin_rig_path() -> Path:
    """The virtual rodent as a rig, made once in the user's cache folder."""
    import os

    from mufasa.bodymodel.rodent_rig import RIG_VERSION
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "mufasa"
    p = base / f"virtual_rodent_v{RIG_VERSION}.rig.npz"                # rebuilt when the rig changes
    if not p.is_file():
        from mufasa.bodymodel.rodent_rig import export_rodent_rig
        export_rodent_rig(p, say=lambda s: None)
    return p


class GaitOverlay:
    """Patch 122kw: paws, support polygon, centre of mass and ZMP from a gait file
    (``<video>_gait.parquet``, :mod:`mufasa.pose3d.gait`), drawn on the floor."""
    kind = "gait"

    def __init__(self, path, look: ModelLook | None = None) -> None:
        from mufasa.pose3d.gait import read_gait
        self.path = str(path)
        self.df, self.meta = read_gait(path)
        self.look = look or ModelLook(style="solid", opacity=0.9)
        self._row = {int(f): i for i, f in enumerate(self.df["frame"])}

    @property
    def name(self) -> str:
        return Path(self.path).name

    def at(self, frame: int) -> dict | None:
        """{paws: {paw: (x, y, load, contact)}, com: (3,), zmp: (2,), margin} for a frame."""
        from mufasa.pose3d.gait import PAWS
        i = self._row.get(int(frame))
        if i is None:
            return None
        r = self.df.iloc[i]
        if not bool(r["valid"]):
            return None
        return {"paws": {p: (float(r[f"{p}_x"]), float(r[f"{p}_y"]), float(r[f"{p}_load"]), int(r[f"{p}_contact"]))
                         for p in PAWS},
                "com": np.array([r["com_x"], r["com_y"], r["com_z"]], float),
                "zmp": np.array([r["zmp_x"], r["zmp_y"]], float), "margin": float(r["zmp_margin_mm"])}

    def info(self, frame: int | None = None) -> str:
        s = self.meta.get("summary", {})
        txt = f"{s.get('steps', '?')} steps, {s.get('mass_g', '?')} g"
        g = self.at(frame) if frame is not None else None
        if g is not None:
            on = [p for p, v in g["paws"].items() if v[3] == 1]
            txt += f" · on the floor: {' '.join(on) or 'none'}"
            if np.isfinite(g["margin"]):
                txt += f" · ZMP margin {g['margin']:.0f} mm"
        return txt

    def spec(self) -> dict:
        return {"kind": "gait", "path": self.path, "look": vars(self.look).copy()}


def load_model(path, pose, **kw):
    """A model from a file: a ``.rig.npz`` (posed to ``pose``), a mesh (placed as is) or a gait
    file (``_gait.parquet``: paws, support, centre of mass)."""
    path = str(path)
    if path.endswith("_gait.parquet"):
        return GaitOverlay(path, **{k: v for k, v in kw.items() if k == "look"})
    if path == "virtual_rodent":
        return PosedRig(builtin_rig_path(), pose, builtin="virtual rodent", **kw)
    if path.endswith(".rig.npz"):
        return PosedRig(path, pose, **kw)
    if Path(path).suffix.lower() in MESH_SUFFIXES:
        return SceneMesh.load(path, **kw)
    raise ValueError(f"{Path(path).name}: not a model (.rig.npz, .obj, .stl or .ply)")


def model_from_spec(spec: dict, pose):
    look = ModelLook(**spec.get("look", {}))
    if spec.get("kind") == "gait":
        return GaitOverlay(spec["path"], look=look)
    if spec.get("kind") == "rig":
        src = "virtual_rodent" if spec.get("builtin") else spec["path"]
        return load_model(src, pose, look=look, size=spec.get("size"))
    return SceneMesh.load(spec["path"], scale=spec.get("scale", 1.0), rot_z_deg=spec.get("rot_z_deg", 0.0),
                          offset=tuple(spec.get("offset", (0, 0, 0))), look=look)


__all__ = ["PoseCache", "GaitOverlay", "MESH_SUFFIXES", "STYLES", "ModelLook", "PosedRig", "SceneMesh", "builtin_rig_path", "load_mesh",
           "load_model", "model_from_spec", "simplify"]
