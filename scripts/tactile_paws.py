#!/usr/bin/env python3
"""Paw placements on the TactileArena runway, from the pressure plates and FreeDLC body markers (122ma).

For each session it takes

* the plates: ``<stem>.M200_T700.tactile-grid.parquet`` (from ``import_tactilearena.py``);
* the body markers: ``<stem>.cam1-triplet.fdlc.parquet`` (FreeDLC's long table: frame,
  individual, bodypart, x, y, likelihood), tracked on that session's video;

and writes, beside the tracking file (or into ``--out``):

* ``<stem>.cam1.paws.parquet``: one row per contact (footfall). Its paw: LF, RF, LH, RH; ``tail``;
  ``testes`` (with a ``testes`` marker in the tracking, ``--testes``: on it, on the midline; 122mo; or
  ``estimate_testes.py``'s ``<tracking>.testes.fdlc.parquet`` beside it, 122mq);
  ``off`` (out of a paw's reach: noise, or something else pressing); ``?`` (no markers then).
  Onset, lift-off, duration, time of peak load; the pressure centroid on the runway (taxels, mm) and
  in the video (``x``, ``y``, the tracking's pixels); where it was against the body and the walking
  path; the body's speed; footprint area (mm²), peak and integrated load; how sure the label is;
  ``part_of`` (a short contact beside a longer one of the same paw: its number);
* ``<stem>.cam1-triplet.paws.fdlc.parquet``: the paws as markers in FreeDLC's long table,
  ``paw_LF`` … ``paw_RH``, at every video frame where that paw is on the floor (likelihood 1; absent
  otherwise): to add to the body markers, or to use as training labels;
* ``<stem>.cam1.paws-qc.png``: the registration and the labels, to check by eye.

Both parquets carry the registration and the settings in their metadata (:func:`read_paws`).

How
---
1. **The runway.** Each board reports, per frame, only the taxels it measured (TactileArena's
   M = 200 budget); the rest were below threshold. A taxel index ``i`` is row ``i // 32``, column
   ``i % 32`` for ``i < 2048`` and row ``(i - 2048) // 32``, column ``(i - 2048) % 32 + 32``
   otherwise, and the boards lie by hardware id 4, 3, 2, 1 along the runway: a 64 × 256 grid at
   2 mm pitch (TactileArena's ``docs/data.md``). Frames are binned (``--dt``, 5 ms), keeping the
   taxels above threshold; a board missing a bin keeps its last one for up to 20 ms.
2. **Contacts.** Pressed taxels connected in space (8-neighbours) and in time (within
   ``--bridge``, 20 ms) form one contact: a paw from touch-down to lift-off.
3. **Registration.** The plates are aligned to the camera from the data: the whole-animal centre
   of pressure (COP) is fitted to the trunk markers' centre (both smoothed over ~a stride) with a
   similarity transform (rotation, one scale, shift), allowing the COP to sit a constant distance
   ahead of the trunk centre along the body. Robust (IRLS), so rearing and the tail don't pull it.
   It places the plates in the plane of the back markers, which is what the labels need. The
   floor itself is a few percent smaller in the image (the markers are ~5 cm up): for paw
   positions exact on the floor, give TactileArena's per-recording homographies
   (``--homography`` / ``--homography-dir``, from ``annotations.zip``); ``x``, ``y`` and the paw
   markers then use them. The view is taken as not mirrored against the runway (TactileArena's
   rig); ``--mirror auto`` tests both.
4. **Labels.** Fore or hind: while walking (the COP moving faster than 80 mm/s), ahead of or
   behind the COP just after touch-down; and along the hips (0) → shoulder (1) axis of the markers.
   Each is split in two per session and the two added as evidence. Left or right: beside the
   walking path, and across the body axis (+ = the animal's left, from the hip markers). Then:

   * the girdles: a hind footfall nearer the left hip marker than the right is evidence for left
     (98.7 % right on its own against the blind labels), a fore footfall likewise for the head's
     left / right markers;
   * the four paws are then tracked through the whole session, walking and standing (beam search
     over labellings, :func:`track_paws`): a paw on the floor can't land elsewhere; a paw lands in
     about the same place against the body from step to step; a paw needs time to swing; walking
     footfalls follow LH → LF → RH → RF or diagonal pairs.

   (``--no-track`` uses the earlier, lighter labelling instead: left / right per limb pair over the
   session, and the walking sequence per bout, ``--no-gait`` without it.)

   Contacts out of a paw's reach are ``off``, or ``tail`` on the tail's markers; on the midline
   behind the hips, the tail. Short contacts beside a longer one take its paw.
5. **Checking.** With TactileArena's blind manual labels (``--blind-labels``, or ``--annotations``
   for the whole ``annotations/`` folder), each session's labels are compared with them
   (``<stem>.camK.paws-validation.csv``, and the summary). On the five sessions tried, 132 of 141
   (93.6 %; 124 without tracking); TactileArena's own pipeline, before curation (their
   ``audit_only_pipeline_label``), gets 79 of 141 (56 %) on the same sessions.

6. **Grams and body weight** (``--calibration``, TactileArena's ``calibration_0_450.json``;
   ``--mass``, their ``mass.csv``, or ``--annotations``). Each board's summed values go through its
   calibration curve as TactileArena did, and each footfall gets its share of its board: ``peak_g``,
   ``mean_g``, ``peak_bw`` (of the day's weight, interpolated between weighings). The summary and
   the metadata hold a weight check: standing and walking time, how often a board was past its
   calibrated top (about 410–420 g), and the median reading as a share of body weight otherwise.
   On the five sessions tried, the plates don't weigh the rat reliably:

   * standing, a board is past its calibrated top 33–86 % of the time (a whole rat on one board
     reads at least its weight), and the readable rest gives 48–93 % of it, lower near the runway's
     ends, where the rat partly stands off the plates;
   * walking, the total reads 46–68 % of body weight, and single footfalls peak at a median 21–38 %
     (a rat's paw normally peaks at roughly twice that);
   * the sensors don't creep (a long contact's load late vs early: median 0.89–1.10), so the
     difference is more likely contact geometry: the curves were made with a fingertip, and their
     README says they weren't validated for paws.

   Use the grams for relative comparisons (left against right, a session against the same rat's
   others), not as forces. ``load_share`` (a footfall's share of everything on the plates, needing no
   calibration) separates standing hind paws (median 43 %) from fore paws (26 %) but made no
   difference to the labels, so it is reported, not used.

Usage
-----
::

    # one session
    python scripts/tactile_paws.py TRACKING.fdlc.parquet --tactile TACTILE.tactile-grid.parquet [--video VIDEO.mp4]
    # all tracked sessions under a folder, finding each one's plates under the tactile root
    python scripts/tactile_paws.py /data/fdlc/thakorN-wl-tactgrid/ --tactile-root /cloud/server/source/tactile-grid \\
        --video-root /cloud/server/source/video --workers 4
    # with TactileArena's annotations (annotations.zip): homographies for paw positions exact on the
    # floor, the blind manual labels to check against, and the weights; with their calibration, grams
    python scripts/tactile_paws.py … --annotations /data/tactilearena/annotations \
        --calibration /path/to/tactilearena.github.io/data/calibration_0_450/calibration_0_450.json

With ``--video`` (or ``--video-root``), the QC figure shows frames with the contacts drawn on them.
The tracking is taken to be in the video's pixels divided by ``video width / --track-width`` (640:
the 640 × 360 triplets of the 1920 × 1080 videos).

Marker names default to the strohA-xw-radstim set (``back_T4`` shoulders, ``hip_left``/``hip_right``,
``tail_V6``, trunk ``back_T4 back_T8 back_L2 back_L6 back_V2 hip_left hip_right``); change them with
``--shoulder``, ``--hip-left``, ``--hip-right``, ``--tail``, ``--trunk``.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

LAYOUT = (4, 3, 2, 1)          # hardware ids, left to right along the runway
ROWS, COLS = 64, 256           # across, along
PITCH_MM = 2.0
PAWS = ("LF", "RF", "LH", "RH")
META_KEY = b"tactile_paws"


# ---------------------------------------------------------------------------------------------
# 1. The runway
# ---------------------------------------------------------------------------------------------
def taxel_rc(i: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A board's taxel index → (row, column) on its 64 × 64 module (TactileArena's convention)."""
    i = np.asarray(i, np.int64)
    left = i < 2048
    j = np.where(left, i, i - 2048)
    return j // 32, j % 32 + np.where(left, 0, 32)


def load_tactile(path) -> tuple[pd.DataFrame, dict]:
    import pyarrow.parquet as pq
    t = pq.read_table(path)
    meta = json.loads((t.schema.metadata or {}).get(b"tactile_grid", b"{}"))
    return t.to_pandas(), meta


class Runway:
    """The runway's pressed taxels, binned in time: ``bins`` (sorted bin numbers), and for each, the
    flat runway indices (row * 256 + column) and values above threshold."""

    def __init__(self, df: pd.DataFrame, meta: dict, dt: float = 0.005, hold: float = 0.02):
        self.dt, self.meta = dt, meta
        thr = int(meta.get("threshold", 700))
        self.n_bins = int(np.ceil(float(meta.get("duration", df.t.max())) / dt)) + 2
        cover = np.zeros((self.n_bins, len(LAYOUT)), bool)
        parts = []
        for bid, g in df.groupby("board_id"):
            k = LAYOUT.index(int(bid))
            b = np.minimum((g.t.to_numpy() / dt).astype(np.int64), self.n_bins - 1)
            cover[b, k] = True
            n = np.fromiter((len(x) for x in g.pixel), np.int64, len(g))
            if n.sum() == 0:
                continue
            px = np.concatenate([np.asarray(x) for x in g.pixel if len(x)]).astype(np.int64)
            v = np.concatenate([np.asarray(x) for x in g.value if len(x)]).astype(np.int64)
            bb = np.repeat(b, n)
            keep = (v >= thr) & (v < 4096)               # 65,280 is the sensors' glitch value
            r, c = taxel_rc(px[keep])
            parts.append((bb[keep], k, r * COLS + c + 64 * k, v[keep]))
        # a board missing a bin (it runs at ~850 Hz) keeps its last bin's taxels, up to `hold`
        nh = max(0, int(round(hold / dt)))
        fill = {}
        for k in range(len(LAYOUT)):
            have = np.flatnonzero(cover[:, k])
            if len(have) == 0:
                continue
            src = np.full(self.n_bins, -1)
            src[have] = have
            src = np.maximum.accumulate(src)
            miss = np.flatnonzero((~cover[:, k]) & (src >= 0) & (np.arange(self.n_bins) - src <= nh))
            fill[k] = (miss, src[miss])
        self.gap = ~cover                                  # (bins, boards): no data
        for k, (miss, _) in fill.items():
            self.gap[miss, k] = False
        B, F, V = [], [], []
        for bb, k, f, v in parts:
            B.append(bb); F.append(f); V.append(v)
            if k in fill and len(fill[k][0]):
                miss, src = fill[k]
                order = np.argsort(bb, kind="stable")
                bs, fs, vs = bb[order], f[order], v[order]
                lo, hi = np.searchsorted(bs, src, "left"), np.searchsorted(bs, src, "right")
                cnt = hi - lo
                if cnt.sum():
                    idx = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi) if b > a])
                    B.append(np.repeat(miss, cnt)); F.append(fs[idx]); V.append(vs[idx])
        if B:
            B, F, V = np.concatenate(B), np.concatenate(F), np.concatenate(V)
        else:
            B = F = V = np.zeros(0, np.int64)
        # max per (bin, taxel)
        key = B * (ROWS * COLS) + F
        order = np.lexsort((-V, key))
        key, V = key[order], V[order]
        first = np.r_[True, key[1:] != key[:-1]]
        key, V = key[first], V[first]
        self.bin_of, self.flat, self.val = key // (ROWS * COLS), key % (ROWS * COLS), V
        self.starts = np.searchsorted(self.bin_of, np.arange(self.n_bins + 1))

    def frame(self, b: int) -> np.ndarray:
        img = np.zeros(ROWS * COLS, np.float64)
        a, z = self.starts[b], self.starts[b + 1]
        img[self.flat[a:z]] = self.val[a:z]
        return img.reshape(ROWS, COLS)

    def cop(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Centre of pressure (column, row) and total load at each time."""
        b = np.clip(np.round(np.asarray(times) / self.dt).astype(np.int64), 0, self.n_bins - 1)
        out, W = np.full((len(b), 2), np.nan), np.zeros(len(b))
        for i, bi in enumerate(b):
            a, z = self.starts[bi], self.starts[bi + 1]
            if z > a:
                w = self.val[a:z].astype(float)
                f = self.flat[a:z]
                W[i] = w.sum()
                out[i] = (np.dot(w, f % COLS) / W[i], np.dot(w, f // COLS) / W[i])
        return out, W


# ---------------------------------------------------------------------------------------------
# 2. Contacts
# ---------------------------------------------------------------------------------------------
class _UF:
    def __init__(self):
        self.p = []

    def add(self) -> int:
        self.p.append(len(self.p))
        return len(self.p) - 1

    def find(self, a: int) -> int:
        p = self.p
        while p[a] != a:
            p[a] = p[p[a]]
            a = p[a]
        return a

    def union(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def load_share(contacts: pd.DataFrame, pieces: pd.DataFrame) -> np.ndarray:
    """Each contact's mean share of the load on the whole runway while it is down (0–1; needs no
    calibration). Standing, hind paws carry more than fore paws (on the blind-labelled sessions, a
    median 43 % against 26 %); walking, they don't differ. As evidence for the labels it made no
    difference, so it is reported, not used."""
    if pieces.empty:
        return np.full(len(contacts), np.nan)
    tot = pieces.groupby("bin").load.sum()
    share = (pieces.load / pieces.bin.map(tot)).groupby(pieces.contact).mean()
    return contacts.contact.map(share).to_numpy(float)


def find_contacts(rw: Runway, bridge: float = 0.02, min_dur: float = 0.03, min_area: int = 4):
    """Contacts (connected in space and, within ``bridge``, in time). Returns (table, pieces): the
    table has one row per contact; ``pieces`` has one row per contact per bin (its load and centroid
    at that time), for the per-frame paw markers."""
    from scipy import ndimage
    nb = max(1, int(round(bridge / rw.dt)))
    last_id = np.full(ROWS * COLS, -1, np.int64)
    last_b = np.full(ROWS * COLS, -10**9, np.int64)
    uf = _UF()
    recs = []     # (piece id, bin, load, sum c, sum r, peak, flat taxels)
    s8 = np.ones((3, 3), bool)
    for b in np.flatnonzero(np.diff(rw.starts) > 0):
        a, z = rw.starts[b], rw.starts[b + 1]
        mask = np.zeros(ROWS * COLS, bool)
        mask[rw.flat[a:z]] = True
        lab, n = ndimage.label(mask.reshape(ROWS, COLS), s8)
        labf = lab.ravel()
        vals = np.zeros(ROWS * COLS)
        vals[rw.flat[a:z]] = rw.val[a:z]
        grown = ndimage.grey_dilation(lab, footprint=s8).ravel()   # a label's 3 × 3 neighbourhood
        for j in range(1, n + 1):
            f = np.flatnonzero(labf == j)
            pid = uf.add()
            near = np.flatnonzero(grown == j)
            recent = near[(b - last_b[near]) <= nb]
            for other in np.unique(last_id[recent]):
                uf.union(pid, int(other))
            w = vals[f]
            recs.append((pid, b, w.sum(), np.dot(w, f % COLS), np.dot(w, f // COLS), w.max(), f))
        if n:                                    # after linking all of this bin's pieces
            ids = np.array([r[0] for r in recs[-n:]])
            for pid, (_, _, _, _, _, _, f) in zip(ids, recs[-n:]):
                last_id[f] = pid
                last_b[f] = b
    if not recs:
        cols = ["contact", "t_on", "t_off", "dur", "t_peak", "col", "row", "area_mm2", "peak_load", "load_integral",
                "gap"]
        return pd.DataFrame(columns=cols), pd.DataFrame(columns=["contact", "bin", "load", "col", "row"])
    root = np.array([uf.find(r[0]) for r in recs])
    pieces = pd.DataFrame({"root": root, "bin": [r[1] for r in recs], "load": [r[2] for r in recs],
                           "sc": [r[3] for r in recs], "sr": [r[4] for r in recs], "peak": [r[5] for r in recs]})
    pieces = pieces.groupby(["root", "bin"], as_index=False).sum()
    rows = []
    taxels: dict[int, set] = {}
    for r, f in zip(root, (x[6] for x in recs)):
        taxels.setdefault(int(r), set()).update(f.tolist())
    gap_any = rw.gap.any(1)
    for r, g in pieces.groupby("root"):
        b0, b1 = int(g.bin.min()), int(g.bin.max()) + 1
        dur = (b1 - b0) * rw.dt
        area = len(taxels[int(r)])
        if dur < min_dur or area < min_area:
            continue
        W = g.load.sum()
        k = int(g.load.to_numpy().argmax())
        rows.append({"root": int(r), "t_on": b0 * rw.dt, "t_off": b1 * rw.dt, "dur": dur,
                     "t_peak": int(g.bin.iloc[k]) * rw.dt, "col": g.sc.sum() / W, "row": g.sr.sum() / W,
                     "area_mm2": area * PITCH_MM ** 2, "peak_load": float(g.load.max()),
                     "load_integral": float(W * rw.dt),
                     "gap": bool(gap_any[max(0, b0 - 2):b1 + 2].any())})
    table = pd.DataFrame(rows).sort_values("t_on").reset_index(drop=True)
    table.insert(0, "contact", np.arange(len(table)))
    idmap = dict(zip(table.root, table.contact))
    pieces = pieces[pieces.root.isin(idmap)].copy()
    pieces["contact"] = pieces.root.map(idmap)
    pieces["col"], pieces["row"] = pieces.sc / pieces.load, pieces.sr / pieces.load
    pieces = pieces[["contact", "bin", "load", "col", "row"]].reset_index(drop=True)
    return table.drop(columns="root"), pieces


# ---------------------------------------------------------------------------------------------
# Grams, and the body-weight check
# ---------------------------------------------------------------------------------------------
def load_calibration(path) -> dict:
    """TactileArena's board calibration (``data/calibration_0_450/calibration_0_450.json``): per
    hardware id, the knots mapping a board's summed taxel values to grams."""
    c = json.loads(Path(path).read_text())["boards"]
    return {int(k.replace("board", "")): (np.asarray(v["pixel_sum_knots"], float), np.asarray(v["force_g_knots"], float))
            for k, v in c.items()}


def board_grams(df: pd.DataFrame, rw: Runway, cal: dict) -> tuple[np.ndarray, np.ndarray]:
    """Each board's load in grams in each time bin, calibrated as TactileArena did: the sum of every
    value a packet reports (below 4096), averaged over the bin's packets, through the board's PCHIP
    curve. Returns (grams (bins, 4 left → right), over (bins, 4): above the calibrated range, where
    grams is NaN). Bins with no packet are NaN and not over."""
    from scipy.interpolate import PchipInterpolator
    g = np.full((rw.n_bins, len(LAYOUT)), np.nan)
    over = np.zeros((rw.n_bins, len(LAYOUT)), bool)
    for hid, grp in df.groupby("board_id"):
        k = LAYOUT.index(int(hid))
        x, y = cal[int(hid)]
        sums = np.fromiter((np.asarray(v, float)[np.asarray(v) < 4096].sum() for v in grp.value), float, len(grp))
        b = np.minimum((grp.t.to_numpy() / rw.dt).astype(np.int64), rw.n_bins - 1)
        n = np.bincount(b, minlength=rw.n_bins)
        mean = np.bincount(b, weights=sums, minlength=rw.n_bins) / np.maximum(n, 1)
        col = np.where(mean < x[0], 0.0, np.nan)
        inr = (mean >= x[0]) & (mean <= x[-1])
        col[inr] = PchipInterpolator(x, y)(mean[inr])
        col[n == 0] = np.nan
        g[:, k] = col
        over[:, k] = (mean > x[-1]) & (n > 0)
    return g, over


def body_weight(mass_csv, rat: str, ymd: str) -> float:
    """The rat's weight (g) on the day, interpolated between weighings (TactileArena's
    ``annotations/mass.csv``: a row per day, M/D/Y, a column per rat); NaN if the rat isn't there."""
    m = pd.read_csv(mass_csv, index_col=0)
    if rat not in m:
        return float("nan")
    days = pd.to_datetime(m.index, format="%m/%d/%Y").as_unit("ns")      # pandas 3: microseconds otherwise (122mn)
    s = m[rat].to_numpy(float)
    ok = np.isfinite(s)
    t = pd.Timestamp(ymd).as_unit("ns").value
    return float(np.interp(t, days.asi8[ok], s[ok]))


def weight_check(g, over, rw: Runway, speed_mm_s, bw: float) -> dict:
    """What the plates read against the body weight: standing (centre of pressure under 30 mm/s,
    something on the plates) and walking (over 80 mm/s). A board past its calibration's top (about
    410–420 g, the weight of a whole rat) can't be read; those bins are counted, not guessed."""
    tot = np.nansum(g, 1)
    anyover = over.any(1)
    data = ~np.isnan(g).all(1) | anyover
    on = data & ((tot > 50) | anyover)
    out = {"body_g": round(bw, 1)}
    for name, m in (("standing", on & (speed_mm_s < 30)), ("walking", on & (speed_mm_s > 80))):
        readable = m & ~anyover & ~np.isnan(g).any(1)
        out[f"{name}_s"] = round(float(m.sum() * rw.dt), 1)
        out[f"{name}_over_range"] = round(float(anyover[m].mean()), 3) if m.any() else float("nan")
        out[f"{name}_bw"] = round(float(np.median(tot[readable]) / bw), 3) if readable.any() and bw > 0 else float("nan")
    return out


def contact_grams(pieces: pd.DataFrame, rw: Runway, g: np.ndarray, over: np.ndarray) -> pd.DataFrame:
    """Each contact's peak and mean load in grams: its board's grams in each bin, shared out by the
    contacts' summed values on that board. NaN where its board was past the calibrated range."""
    if pieces.empty:
        return pd.DataFrame(columns=["peak_g", "mean_g"])
    k = np.clip((pieces.col.to_numpy() // 64).astype(int), 0, len(LAYOUT) - 1)
    b = pieces.bin.to_numpy()
    board_of = (rw.flat % COLS) // 64
    key = rw.bin_of * len(LAYOUT) + board_of
    board_load = pd.Series(rw.val.astype(float)).groupby(key).sum()
    bl = pd.Series(b * len(LAYOUT) + k).map(board_load).to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        grams = g[b, k] * pieces.load.to_numpy() / bl
    beyond = over[b, k]
    t = pd.DataFrame({"contact": pieces.contact, "g": grams, "beyond": beyond})
    agg = t.groupby("contact").agg(peak_g=("g", "max"), mean_g=("g", "mean"), beyond=("beyond", "any"))
    agg.loc[agg.beyond, ["peak_g", "mean_g"]] = np.nan          # its board went past the calibration
    return agg[["peak_g", "mean_g"]]


# ---------------------------------------------------------------------------------------------
# 3. Registration and the body
# ---------------------------------------------------------------------------------------------
def load_tracking(path, n_frames: int | None = None) -> dict:
    tr = pd.read_parquet(path)
    if "individual" in tr and tr.individual.nunique() > 1:
        tr = tr[tr.individual == tr.individual.iloc[0]]
    n = n_frames or int(tr.frame.max()) + 1
    out = {}
    for bp, g in tr.groupby("bodypart"):
        g = g.drop_duplicates("frame").set_index("frame").reindex(range(n))
        out[bp] = (g[["x", "y"]].to_numpy(float), g.likelihood.to_numpy(float))
    return out


def marker_at(P: dict, name: str, times, cam_t, lmin: float, max_gap: float = 0.1) -> np.ndarray:
    """A marker's position at the given times, linearly interpolated between confident frames
    (NaN further than ``max_gap`` from one)."""
    times = np.asarray(times, float)
    out = np.full((len(times), 2), np.nan)
    if name not in P:
        return out
    xy, lk = P[name]
    n = min(len(xy), len(cam_t))
    ok = np.flatnonzero((lk[:n] > lmin) & np.isfinite(xy[:n, 0]))
    if len(ok) < 2:
        return out
    t = cam_t[ok]
    for d in (0, 1):
        out[:, d] = np.interp(times, t, xy[ok, d])
    i = np.clip(np.searchsorted(t, times), 1, len(t) - 1)
    near = np.minimum(abs(t[i] - times), abs(t[i - 1] - times))
    out[near > max_gap] = np.nan
    return out


def body_frame(P, times, cam_t, names, lmin):
    """Hips' midpoint, the body axis (to the shoulder marker), its length and the unit vector to the
    animal's left, at each time."""
    hl = marker_at(P, names["hip_left"], times, cam_t, lmin)
    hr = marker_at(P, names["hip_right"], times, cam_t, lmin)
    sh = marker_at(P, names["shoulder"], times, cam_t, lmin)
    O = (hl + hr) / 2
    ax = sh - O
    L = np.linalg.norm(ax, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ef = ax / L[:, None]
    el = np.c_[-ef[:, 1], ef[:, 0]]
    side = np.sign(np.einsum("ij,ij->i", hl - hr, el))
    el = el * side[:, None]
    return O, ef, el, L


def trunk_centre(P, names, lmin) -> np.ndarray:
    pts = [np.where((P[b][1] > lmin)[:, None], P[b][0], np.nan) for b in names["trunk"] if b in P]
    if not pts:
        raise SystemExit(f"none of the trunk markers {names['trunk']} are in the tracking")
    xs = np.stack(pts)
    n = np.isfinite(xs[:, :, 0]).sum(0)
    c = np.full(xs.shape[1:], np.nan)
    has = n > 0
    c[has] = np.nanmean(xs[:, has], 0)
    c[n < min(3, len(pts))] = np.nan
    return c


def _nan_smooth(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing along axis 0 that ignores NaNs (and stays NaN where there was nothing)."""
    from scipy.ndimage import gaussian_filter1d
    ok = np.isfinite(x).all(1)
    wt = gaussian_filter1d(ok.astype(float), sigma)
    out = np.stack([gaussian_filter1d(np.where(ok, x[:, k], 0.0), sigma) for k in range(x.shape[1])], 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = out / wt[:, None]
    out[~ok | (wt < 0.3)] = np.nan
    return out


def similarity(p, mirror: bool) -> np.ndarray:
    a, b, tx, ty = p[:4]
    s = -1.0 if mirror else 1.0
    return np.array([[a, -s * b, tx], [b, s * a, ty], [0, 0, 1.0]])


def apply_h(H: np.ndarray, xy: np.ndarray) -> np.ndarray:
    q = np.c_[np.asarray(xy, float), np.ones(len(xy))] @ H.T
    return q[:, :2] / q[:, 2:3]


def register(cop, load, centre, ef, min_load, mirror: bool | None = False) -> dict:
    """Fit runway (column, row) → tracking pixels: centre ≈ H·COP − β·ef (β: how far ahead of the
    trunk centre the COP sits). Robust IRLS. ``mirror``: False (TactileArena's rig: the overhead
    view and the taxel grid differ by a rotation), True, or None to try both and keep the better
    (which needs the animal to have moved across the runway as well as along it)."""
    ok = np.isfinite(centre[:, 0]) & np.isfinite(ef[:, 0]) & np.isfinite(cop[:, 0]) & (load > min_load)
    if ok.sum() < 30:
        raise RuntimeError(f"too few frames with both the animal on the plates and the markers ({ok.sum()})")
    C, R, Y, E = cop[ok, 0], cop[ok, 1], centre[ok], ef[ok]
    n = len(C)
    best = None
    for mirror in ((False, True) if mirror is None else (bool(mirror),)):
        s = -1.0 if mirror else 1.0
        Mx = np.c_[C, -s * R, np.ones(n), np.zeros(n), -E[:, 0]]
        My = np.c_[s * R, C, np.zeros(n), np.ones(n), -E[:, 1]]
        D, y, w = np.r_[Mx, My], np.r_[Y[:, 0], Y[:, 1]], np.ones(n)
        for _ in range(20):
            ww = np.r_[w, w]
            p = np.linalg.lstsq(D * ww[:, None], y * ww, rcond=None)[0]
            res = np.hypot(Mx @ p - Y[:, 0], My @ p - Y[:, 1])
            sc = 1.4826 * np.median(res) + 1e-6
            w = np.sqrt(np.clip(2 * sc / np.maximum(res, 1e-9), 0, 1))
        med = float(np.median(res))
        if best is None or med < best["residual_px"]:
            H = similarity(p, mirror)
            best = {"H": H, "mirror": mirror, "residual_px": med, "cop_ahead_px": float(p[4]), "frames": int(n),
                    "scale_px_per_mm": float(np.hypot(p[0], p[1]) / PITCH_MM),
                    "rotation_deg": float(np.degrees(np.arctan2(p[1], p[0])))}
    return best


def fit_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """3 × 3 projective transform taking src (N, 2) to dst (N, 2) (DLT)."""
    A = []
    for (x, y), (u, v) in zip(np.asarray(src, float), np.asarray(dst, float)):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(A, float))
    H = vt[-1].reshape(3, 3)
    return H / H[2, 2]


def load_homography(path, video_size=(1920, 1080), track_width: int = 640) -> np.ndarray:
    """The floor's registration, runway (column, row) taxels → tracking pixels, from

    * TactileArena's ``annotations/homographies/*_homography.mat``: the runway corners
      (``src_pts``, MATLAB's 1-based pixels in the video turned 180° when
      ``calibration_frame_transform`` is ``rot180``) and their taxels (``dst_pts``);
    * or a 3 × 3 matrix (``.npy``, ``.json``, text) already in that direction."""
    path = Path(path)
    if path.suffix == ".mat":
        import scipy.io as sio
        m = sio.loadmat(path, squeeze_me=True)
        src = np.asarray(m["src_pts"], float) - 1.0                 # to 0-based
        dst = np.asarray(m["dst_pts"], float)
        ft = str(m.get("calibration_frame_transform", "rot180"))
        w, h = video_size
        if "rot180" in ft:
            src = np.c_[w - 1 - src[:, 0], h - 1 - src[:, 1]]
        return fit_homography(dst, src * (track_width / w))
    if path.suffix == ".npy":
        return np.load(path).astype(float)
    if path.suffix == ".json":
        return np.asarray(json.loads(path.read_text()), float)
    return np.loadtxt(path).astype(float)


# ---------------------------------------------------------------------------------------------
# 4. Assignment
# ---------------------------------------------------------------------------------------------
def split_fore_hind(x: np.ndarray, w: np.ndarray, init=(0.35, 0.95), iters: int = 50) -> tuple[float, float]:
    """Weighted 2-means along the body axis: (the boundary between hind and fore, its spread).
    Starts from hind under the hips' end and fore under the shoulder; falls back to the midway point
    when the data don't split."""
    m = np.array(init, float)
    for _ in range(iters):
        k = np.abs(x[:, None] - m[None]).argmin(1)
        new = np.array([np.average(x[k == j], weights=w[k == j]) if (k == j).sum() >= 3 else m[j] for j in (0, 1)])
        if np.allclose(new, m):
            break
        m = new
    if not (0.2 < m[1] - m[0] < 1.5):
        m = np.array(init, float)
    k = np.abs(x[:, None] - m[None]).argmin(1)
    spread = np.sqrt(np.average((x - m[k]) ** 2, weights=w)) if len(x) else 0.15
    return float(m.mean()), float(max(spread, 0.05))


def assign_sides(t_on, t_off, logit, alternate: float, p_alt: float = 0.8,
                 walking=None, min_stance: float = 0.08) -> tuple[np.ndarray, np.ndarray]:
    """Left (1) / right (0) for one limb pair's contacts (in onset order).

    Each contact's evidence (``logit``: log-odds of left) is its lateral position. Each is tied to one earlier
    contact: the latest one still on the floor when it lands (then they must be opposite paws), or
    else the one before it (in walking, within ``alternate`` s, the sides alternate). The ties form
    a tree, solved exactly (max-product). Contacts shorter than ``min_stance`` (toe taps,
    fragments) take no part in the ties and go by their evidence. Returns the side and the
    evidence's confidence in it."""
    n = len(t_on)
    if n == 0:
        return np.zeros(0, int), np.zeros(0)
    t_on, t_off = np.asarray(t_on, float), np.asarray(t_off, float)
    pL = 1 / (1 + np.exp(-np.clip(np.nan_to_num(np.asarray(logit, float)), -30, 30)))
    pL = np.clip(pL, 1e-3, 1 - 1e-3)
    emit = np.log(np.c_[1 - pL, pL])                  # (n, [R, L])
    walking = np.ones(n, bool) if walking is None else np.asarray(walking, bool)
    chain = np.flatnonzero(t_off - t_on >= min_stance - 1e-9)
    parent = np.full(n, -1)
    trans = {}
    for k, i in enumerate(chain):
        if k == 0:
            continue
        prev = chain[:k]
        on_floor = prev[t_off[prev] > t_on[i] + 0.005]
        if len(on_floor):
            j, ps = int(on_floor[np.argmax(t_on[on_floor])]), 0.02
        else:
            j = int(prev[-1])
            ps = 1 - p_alt if (t_on[i] - t_off[j] < alternate and walking[i] and walking[j]) else 0.5
        parent[i] = j
        trans[i] = np.log(np.array([[ps, 1 - ps], [1 - ps, ps]]))    # [parent side, own side]
    children: dict[int, list[int]] = {}
    for i in chain:
        if parent[i] >= 0:
            children.setdefault(int(parent[i]), []).append(int(i))
    # upward pass (children land after their parent: reverse onset order)
    up = {}                                            # message to the parent, per parent side
    best_own = {}                                      # argmax own side, per parent side
    belief = emit.copy()
    for i in chain[::-1]:
        for c in children.get(int(i), []):
            belief[i] += up[c]
        if parent[i] >= 0:
            cand = trans[i] + belief[i][None, :]
            up[int(i)] = cand.max(1)
            best_own[int(i)] = cand.argmax(1)
    s = (emit[:, 1] > emit[:, 0]).astype(int)
    for i in chain:                                    # downward decode, in onset order
        s[i] = int(belief[i].argmax()) if parent[i] < 0 else int(best_own[int(i)][s[parent[i]]])
    conf = np.where(s == 1, pL, 1 - pL)
    return s, conf


def cop_path(rw: Runway, smooth: float = 0.15, min_load: float = 14000):
    """The whole-animal centre of pressure through the session, smoothed (Gaussian, ``smooth`` s):
    position (column, row) and velocity (mm/s) at every bin, and where it is defined."""
    from scipy.ndimage import gaussian_filter1d
    t = np.arange(rw.n_bins) * rw.dt
    c, load = rw.cop(t)
    ok = load > min_load
    s = smooth / rw.dt
    wt = gaussian_filter1d(ok.astype(float), s)
    out = np.full_like(c, np.nan)
    for k in (0, 1):
        out[:, k] = gaussian_filter1d(np.where(ok, c[:, k], 0.0), s) / np.maximum(wt, 1e-9)
    out[wt < 0.5] = np.nan
    v = np.gradient(out, axis=0) / rw.dt * PITCH_MM
    return out, v


CYCLE = ("LH", "LF", "RH", "RF")                 # the walking sequence
# P(next footfall | this one), by steps along the cycle: +1 the walking sequence, +3 (= −1) the
# diagonal partner first (trotting), +2 the other girdle's opposite paw, 0 the same paw again
GAIT_STEP = {1: 0.6, 3: 0.23, 2: 0.15, 0: 0.02}


def gait_sequence(fore_logit: np.ndarray, left_fore: np.ndarray, left_hind: np.ndarray | None = None
                  ) -> tuple[np.ndarray, np.ndarray]:
    """The most likely paws for a bout's footfalls in onset order (indices into CYCLE), and each
    one's evidence-alone probability of that paw. ``left_fore``/``left_hind``: the log-odds of left
    if the footfall is a fore / a hind paw (the girdles give different evidence)."""
    n = len(fore_logit)
    left_hind = left_fore if left_hind is None else left_hind

    def p(x):
        return np.clip(1 / (1 + np.exp(-np.clip(np.nan_to_num(np.asarray(x, float)), -30, 30))), 1e-3, 1 - 1e-3)

    pf, plf, plh = p(fore_logit), p(left_fore), p(left_hind)
    fore = np.array([k in (1, 3) for k in range(4)])
    left = np.array([k in (0, 1) for k in range(4)])
    pl = np.where(fore[None, :], plf[:, None], plh[:, None])
    E = np.log(np.where(fore, pf[:, None], 1 - pf[:, None])) + np.log(np.where(left[None, :], pl, 1 - pl))
    T = np.log(np.array([[GAIT_STEP[(j - i) % 4] for j in range(4)] for i in range(4)]))
    V = E[0] - np.log(4)
    back = np.zeros((n, 4), int)
    for t in range(1, n):
        c = V[:, None] + T
        back[t] = c.argmax(0)
        V = c.max(0) + E[t]
    out = np.zeros(n, int)
    out[-1] = int(V.argmax())
    for t in range(n - 1, 0, -1):
        out[t - 1] = back[t, out[t]]
    return out, np.exp(E[np.arange(n), out])


def track_paws(t_on, t_off, pos_mm, fore_logit, left_fore, left_hind, ax, lat, walking, *, beam: int = 64,
               same_mm: float = 12.0, sd_ax: float = 0.12, sd_lat: float = 0.08, recall: float = 2.0,
               min_swing: float = 0.04, alternate: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """The four paws tracked through the session: each footfall (in onset order) is given to one of
    LH, LF, RH, RF (indices into CYCLE) by beam search over whole labellings, scoring

    * the footfall's own evidence (fore / hind, and left / right for each girdle);
    * the paw's state: a paw still on the floor can't land elsewhere (unless it's the same spot,
      within ``same_mm``: one footprint split), and a paw that just lifted can't land again sooner
      than ``min_swing`` s;
    * the paw's movement: from step to step a paw lands in about the same place against the body
      (axial ``sd_ax``, lateral ``sd_lat`` body lengths), if its last touchdown was within ``recall`` s
      (twice the spread across a change between walking and standing);
    * the gait: successive walking footfalls follow LH → LF → RH → RF, or diagonal pairs.

    Returns (paw index, the footfall's own evidence for that paw as a probability among the four)."""
    n = len(t_on)
    if n == 0:
        return np.zeros(0, int), np.zeros(0)

    def lp(x):
        x = np.clip(np.nan_to_num(np.asarray(x, float)), -30, 30)
        return -np.logaddexp(0, -x), -np.logaddexp(0, x)       # log p(true), log p(false)

    f_yes, f_no = lp(fore_logit)
    lf_yes, lf_no = lp(left_fore)
    lh_yes, lh_no = lp(left_hind)
    fore = (False, True, False, True)
    left = (True, True, False, False)
    ev = np.zeros((n, 4))
    for k in range(4):
        ev[:, k] = (f_yes if fore[k] else f_no) + ((lf_yes if left[k] else lf_no) if fore[k]
                                                    else (lh_yes if left[k] else lh_no))
    step = np.log(np.array([[GAIT_STEP[(j - i) % 4] for j in range(4)] for i in range(4)]))
    # a beam entry: (score, labels list, per-paw state tuple(last index or -1), last walking label)
    beams = [(0.0, [], (-1, -1, -1, -1), -1)]
    for i in range(n):
        cand = []
        for score, labs, last, prev in beams:
            for k in range(4):
                s = score + ev[i, k]
                j = last[k]
                if j >= 0:
                    on_floor = t_off[j] > t_on[i] + 0.005
                    dist = float(np.hypot(*(pos_mm[i] - pos_mm[j])))
                    if on_floor and dist > same_mm:
                        s -= 8.0
                    elif not on_floor and t_on[i] - t_off[j] < min_swing and dist > same_mm:
                        s -= 4.0
                    if t_on[i] - t_on[j] < recall and dist > same_mm and np.isfinite(ax[i]) and np.isfinite(ax[j]):
                        widen = 1.0 if walking[i] == walking[j] else 2.0
                        z = ((ax[i] - ax[j]) / (sd_ax * widen)) ** 2 + ((lat[i] - lat[j]) / (sd_lat * widen)) ** 2
                        s -= min(0.5 * z, 6.0)
                if walking[i] and prev >= 0 and walking[prev] and t_on[i] - t_on[prev] < alternate:
                    s += step[labs[prev], k]
                new_last = last[:k] + (i,) + last[k + 1:]
                cand.append((s, labs + [k], new_last, i if walking[i] else prev))
        cand.sort(key=lambda c: -c[0])
        # keep the best per distinct recent state, then the beam's width
        seen, beams = set(), []
        for c in cand:
            key = (c[2], c[1][-1])
            if key in seen:
                continue
            seen.add(key)
            beams.append(c)
            if len(beams) >= beam:
                break
    labs = np.array(beams[0][1])
    # confidence: what the footfall's own evidence gives the chosen paw, among the four
    p = np.exp(ev - ev.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return labs, p[np.arange(n), labs]


def assign(contacts: pd.DataFrame, P, cam_t, H, names, lmin, alternate: float, path=None, dt: float = 0.005, H_floor=None,
           walk_mm_s: float = 80.0, off_body: float = 0.6, min_stance: float = 0.08, fragment_mm: float = 16.0,
           lateral_mm: float = 10.0, gait: bool = True, girdle_sd: float = 0.08, track: bool = True,
           testes_r: float = 0.12) -> pd.DataFrame:
    """Label each contact LF, RF, LH, RH, tail, testes (where a testes marker is tracked), off (away
    from the animal) or ? (no markers).

    While walking (the centre of pressure moving faster than ``walk_mm_s``), a footfall is placed
    against the walking path: ahead of the centre of pressure (fore) or behind (hind), and to its
    left or right. Standing still, against the body markers: along the hips → shoulder axis, and
    across it. Both are used for the side when both are there."""
    d = contacts.copy()
    if d.empty:
        for c in ("paw", "x", "y", "axial", "lateral", "forward_mm", "side_mm", "speed_mm_s", "moving", "confidence",
                  "part_of"):
            d[c] = []
        return d
    tm = (d.t_on + np.minimum(d.dur, 0.3) / 2).to_numpy()            # early stance
    Q = apply_h(H, d[["col", "row"]].to_numpy())                    # in the markers' plane
    Qf = Q if H_floor is None else apply_h(H_floor, d[["col", "row"]].to_numpy())   # on the floor
    d["x"], d["y"] = Qf[:, 0], Qf[:, 1]
    O, ef, el, L = body_frame(P, tm, cam_t, names, lmin)
    with np.errstate(invalid="ignore", divide="ignore"):
        ax = np.einsum("ij,ij->i", Q - O, ef) / L
        lat = np.einsum("ij,ij->i", Q - O, el) / L
    d["axial"], d["lateral"] = ax, lat
    # against the walking path, just after touch-down
    fwd = np.full(len(d), np.nan)
    side_mm = np.full(len(d), np.nan)
    speed = np.full(len(d), np.nan)
    if path is not None:
        cp, v = path
        b = np.clip(np.round((d.t_on.to_numpy() + 0.04) / dt).astype(np.int64), 0, len(cp) - 1)
        rel = (d[["col", "row"]].to_numpy() - cp[b]) * PITCH_MM
        sp = np.linalg.norm(v[b], axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            hu = v[b] / sp[:, None]
            # the animal's left of its heading, from the top-down view (image y down: left = (h_y, -h_x)),
            # brought back to the runway
            A = H[:2, :2]
            hi = hu @ A.T
            left_i = np.c_[hi[:, 1], -hi[:, 0]]
            left_r = left_i @ np.linalg.inv(A).T
            left_r /= np.linalg.norm(left_r, axis=1, keepdims=True)
            fwd = np.einsum("ij,ij->i", rel, hu)
            side_mm = np.einsum("ij,ij->i", rel, left_r)
        speed = sp
    d["forward_mm"], d["side_mm"], d["speed_mm_s"] = fwd, side_mm, speed
    walking = np.nan_to_num(speed) > walk_mm_s
    # how far the contact is from the animal's body, and from its tail (any marker named tail…), in
    # body lengths, from the nearest confident marker
    near, near_t = np.full(len(d), np.inf), np.full(len(d), np.inf)
    for bp in P:
        m = marker_at(P, bp, tm, cam_t, lmin)
        with np.errstate(invalid="ignore"):
            dist = np.linalg.norm(Q - m, axis=1)
        if bp.lower().startswith("tail"):
            near_t = np.fmin(near_t, dist)
        else:
            near = np.fmin(near, dist)
    with np.errstate(invalid="ignore", divide="ignore"):
        near, near_t = near / L, near_t / L
    known = np.isfinite(ax) & np.isfinite(lat) & (L > 5)
    # out of a paw's reach: far from the body, or beside / beyond it in the body's frame
    reach = (near <= off_body) & (np.abs(lat) <= 0.5) & (ax > -0.4) & (ax < 1.7)
    # walking fast, the markers can lag the body; a contact in step with the walking path is a paw
    with np.errstate(invalid="ignore"):
        reach |= walking & (fwd > -70) & (fwd < 130) & (np.abs(side_mm) < 45)
    on_tail = known & ~reach & (near_t < 0.15)                    # the tail lying on the runway
    off = known & ~reach & ~on_tail
    tl = marker_at(P, names["tail"], tm, cam_t, lmin)
    with np.errstate(invalid="ignore"):
        near_tail = np.linalg.norm(Q - tl, axis=1) < 0.15 * L
    on_path = walking & np.isfinite(fwd) & np.isfinite(side_mm)
    # the tail: on the midline behind the hips (standing), or near the tail marker and well behind
    # the centre of pressure (walking: the body frame is less reliable at speed than the path)
    tail_still = (ax < 0.12) & (np.abs(lat) < 0.12) | (near_tail & (ax < 0.15))
    tail_walk = near_tail & (fwd < -45) & (np.abs(side_mm) < 12)
    tail = (known & ~off & np.where(on_path, tail_walk, tail_still)) | on_tail
    # 122mo: the testes, where the tracking has them: a contact on the midline within ``testes_r`` body
    # lengths of the marker, and nearer it than the tail's, is the testes pressing (as when the rat sits)
    testes = np.zeros(len(d), bool)
    if names.get("testes") and names["testes"] in P:
        te = marker_at(P, names["testes"], tm, cam_t, lmin)
        with np.errstate(invalid="ignore"):
            dte = np.linalg.norm(Q - te, axis=1)
            dtl = np.linalg.norm(Q - tl, axis=1)
            testes = (np.isfinite(dte) & (dte < testes_r * L) & (np.abs(np.nan_to_num(lat, nan=9.0)) < testes_r)
                      & ~(dtl < dte) & ~off)
        tail &= ~testes
    limb = ((known & ~tail & ~off) | (~known & on_path)) & ~testes
    w = np.sqrt(np.maximum(d.load_integral.to_numpy(), 1.0))
    paw = np.array(["?"] * len(d), dtype=object)
    conf = np.full(len(d), np.nan)
    paw[tail], paw[off], paw[testes] = "tail", "off", "testes"
    if limb.sum() >= 4:
        # fore or hind: the evidence of the walking path (ahead of / behind the centre of pressure)
        # and of the markers (along the hips → shoulder axis), each split in two per session, added
        # as log-odds
        long_ = d.dur.to_numpy() >= min_stance
        fore_logit = np.zeros(len(d))
        wk = limb & on_path
        fit = wk & long_
        if fit.sum() >= 6:
            bnd, spr = split_fore_hind(fwd[fit], w[fit] / w[fit].mean(), init=(-10.0, 60.0))
            fore_logit[wk] += np.clip((fwd[wk] - bnd) / (spr / 2), -4, 4)
        mk = limb & known & (ax > -0.4) & (ax < 1.7)
        fit = mk & long_ & walking
        if fit.sum() < 12:
            fit = mk & long_
        if fit.sum() >= 4:
            bnd, spr = split_fore_hind(ax[fit], w[fit] / w[fit].mean())
            fore_logit[mk] += np.clip((ax[mk] - bnd) / (spr / 2), -4, 4)
        is_hind = limb & (fore_logit < 0)
        p_fh = 1 / (1 + np.exp(-np.abs(fore_logit)))
        sig = 0.5 * max(np.nanmedian(np.abs(lat[limb & known])) if (limb & known).any() else 0.1, 0.05)
        logit = np.where(np.isfinite(lat), lat / sig, 0.0) + np.where(on_path, np.nan_to_num(side_mm) / lateral_mm, 0.0)
        # the girdles: a hind paw hangs from its hip, a fore paw from its shoulder (nearest the same
        # side's head marker); which side's joint the footfall is nearer, in units of girdle_sd
        # body lengths
        def nearer_left(left_name, right_name):
            ml = marker_at(P, left_name, tm, cam_t, lmin)
            mr = marker_at(P, right_name, tm, cam_t, lmin)
            with np.errstate(invalid="ignore", divide="ignore"):
                g = (np.linalg.norm(Q - mr, axis=1) - np.linalg.norm(Q - ml, axis=1)) / (girdle_sd * L)
            return np.clip(np.nan_to_num(g), -6, 6)
        left_hind = logit + nearer_left(names["hip_left"], names["hip_right"])
        left_fore = logit + nearer_left(names.get("head_left", ""), names.get("head_right", ""))
        for hind in (False, True):
            idx = np.flatnonzero(limb & (is_hind == hind))
            idx = idx[np.argsort(d.t_on.to_numpy()[idx], kind="stable")]
            ev = left_hind if hind else left_fore
            side, cc = assign_sides(d.t_on.to_numpy()[idx], d.t_off.to_numpy()[idx], ev[idx], alternate,
                                    walking=walking[idx], min_stance=min_stance)
            for i, s_, c_ in zip(idx, side, cc):
                paw[i] = ("L" if s_ == 1 else "R") + ("H" if hind else "F")
                conf[i] = c_ * p_fh[i]
        if track:
            # the four paws tracked through the session (overrides the pairwise passes)
            seq = np.flatnonzero(limb & long_)
            seq = seq[np.argsort(d.t_on.to_numpy()[seq], kind="stable")]
            pos = d[["col", "row"]].to_numpy()[seq] * PITCH_MM
            lab, pp = track_paws(d.t_on.to_numpy()[seq], d.t_off.to_numpy()[seq], pos, fore_logit[seq],
                                 left_fore[seq], left_hind[seq], ax[seq], lat[seq], walking[seq],
                                 alternate=alternate)
            for i, k, q in zip(seq, lab, pp):
                paw[i], conf[i] = CYCLE[k], q
        elif gait:
            # walking bouts: the four paws together, as a sequence (Viterbi over the footfalls in
            # onset order): mostly the walking sequence LH → LF → RH → RF, or its reverse pairing
            # when trotting; rarely the same paw twice
            seq = np.flatnonzero(limb & on_path & long_)
            seq = seq[np.argsort(d.t_on.to_numpy()[seq], kind="stable")]
            t_on = d.t_on.to_numpy()
            bouts = np.split(seq, np.flatnonzero(np.diff(t_on[seq]) > alternate) + 1) if len(seq) else []
            for bout in bouts:
                if len(bout) < 3:
                    continue
                lab, pp = gait_sequence(fore_logit[bout], left_fore[bout], left_hind[bout])
                for i, k, q in zip(bout, lab, pp):
                    paw[i], conf[i] = CYCLE[k], q
    moving = walking
    # short contacts beside a longer one of a paw (a toe re-touching, a footprint split in two) are
    # that paw's
    part_of = np.full(len(d), -1)
    t_on, t_off, dur = d.t_on.to_numpy(), d.t_off.to_numpy(), d.dur.to_numpy()
    cr = d[["col", "row"]].to_numpy()
    main = np.flatnonzero(np.isin(paw, PAWS) & (dur >= min_stance))
    for i in np.flatnonzero(np.isin(paw, PAWS) & (dur < min_stance)):
        cand = main[(t_on[main] - 0.05 < t_off[i]) & (t_off[main] + 0.05 > t_on[i])]
        if len(cand):
            dist = np.linalg.norm(cr[cand] - cr[i], axis=1) * PITCH_MM
            j = cand[np.argmin(dist)]
            if dist.min() <= fragment_mm:
                paw[i], conf[i], part_of[i] = paw[j], conf[j], d.contact.iloc[j]
    d["paw"], d["confidence"], d["part_of"] = paw, conf, part_of
    d["moving"] = moving
    return d


NEXT_PAW = {"LH": "LF", "LF": "RH", "RH": "RF", "RF": "LH"}       # the rat's walking sequence


def walking_order(d: pd.DataFrame, min_stance: float = 0.08, max_gap: float = 0.5) -> tuple[float, int]:
    """Of successive footfalls while walking, the share that follow the walking sequence
    LH → LF → RH → RF → LH: how much of the walking was a lateral-sequence walk (the labels lean on
    it within bouts, so it is a description, not a check). Returns (share, transitions counted)."""
    w = d[d.paw.isin(PAWS) & d.moving.astype(bool) & (d.dur >= min_stance) & (d.part_of < 0)].sort_values("t_on")
    if len(w) < 2:
        return float("nan"), 0
    p, t = w.paw.to_numpy(), w.t_on.to_numpy()
    ok = np.diff(t) < max_gap
    hits = np.array([NEXT_PAW[a] == b for a, b in zip(p[:-1], p[1:])])
    n = int(ok.sum())
    return (float(hits[ok].mean()) if n else float("nan")), n


# ---------------------------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------------------------
def paw_markers(d: pd.DataFrame, pieces: pd.DataFrame, H, cam_t, dt) -> pd.DataFrame:
    """The paws as FreeDLC markers: at each video frame, each paw on the floor at its pressure
    centroid in that frame's bin."""
    lab = d.set_index("contact").paw
    p = pieces[pieces.contact.isin(lab.index[lab.isin(PAWS)])].copy()
    if p.empty:
        return pd.DataFrame(columns=["frame", "individual", "bodypart", "x", "y", "likelihood"])
    p["paw"] = p.contact.map(lab)
    fb = np.round(cam_t / dt).astype(np.int64)                    # each video frame's bin
    rows = []
    by_bin = {b: g for b, g in p.groupby("bin")}
    for f, b in enumerate(fb):
        g = by_bin.get(int(b))
        if g is None:
            continue
        for paw, gg in g.groupby("paw"):
            k = gg.load.to_numpy().argmax()
            rows.append((f, paw, gg.col.iloc[k], gg.row.iloc[k]))
    if not rows:
        return pd.DataFrame(columns=["frame", "individual", "bodypart", "x", "y", "likelihood"])
    m = pd.DataFrame(rows, columns=["frame", "paw", "col", "row"])
    q = apply_h(H, m[["col", "row"]].to_numpy())
    return pd.DataFrame({"frame": m.frame.astype(np.int64), "individual": "single", "bodypart": "paw_" + m.paw,
                         "x": q[:, 0], "y": q[:, 1], "likelihood": 1.0})


COLORS = {"LF": "#1f77b4", "RF": "#ff7f0e", "LH": "#2ca02c", "RH": "#d62728", "tail": "#9467bd", "testes": "#8c564b",
          "off": "#bcbd22",
          "?": "#7f7f7f"}


def qc_figure(path, d, reg, rw, H, P, cam_t, names, lmin, video=None, scale=1.0, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(17, 12))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.1, 1, 1])
    # gait diagram
    a = fig.add_subplot(gs[0, :])
    order = ["LF", "RF", "LH", "RH", "tail", "testes", "off", "?"]
    for i, p in enumerate(order):
        g = d[d.paw == p]
        a.broken_barh(list(zip(g.t_on, g.dur)), (i - 0.4, 0.8), color=COLORS[p])
    gaps = np.flatnonzero(rw.gap.all(1))
    if len(gaps):
        a.plot(gaps * rw.dt, np.full(len(gaps), -0.8), "|", color="k", ms=4, alpha=.3)
    a.set_yticks(range(len(order)), order)
    a.invert_yaxis()
    a.set_xlabel("time (s)")
    a.set_title(f"{title}  —  {len(d)} contacts: " + ", ".join(f"{p} {int((d.paw == p).sum())}" for p in order)
                + f"  |  registration: {reg['residual_px']:.1f} px median, {reg['scale_px_per_mm']:.3f} px/mm, "
                  f"{reg['rotation_deg']:.1f}°{' mirrored' if reg['mirror'] else ''}", fontsize=10)
    # body-frame scatter
    b = fig.add_subplot(gs[1, 0])
    for p in order:
        g = d[d.paw == p]
        b.scatter(g.lateral, g.axial, s=8, c=COLORS[p], label=p, alpha=.7)
    b.axhline(0, c="k", lw=.5)
    b.axhline(1, c="k", lw=.5, ls=":")
    b.axvline(0, c="k", lw=.5)
    b.set(xlim=(-0.8, 0.8), ylim=(-0.5, 1.5), xlabel="lateral / body length (+ left)",
          ylabel="axial (hips 0 → shoulder 1)")
    b.legend(fontsize=7, loc="lower right")
    # runway map
    c = fig.add_subplot(gs[1, 1:])
    for p in order:
        g = d[d.paw == p]
        c.scatter(g.col * PITCH_MM, g.row * PITCH_MM, s=np.clip(g.area_mm2 / 4, 3, 60), c=COLORS[p], alpha=.7)
    c.set(xlim=(0, COLS * PITCH_MM), ylim=(ROWS * PITCH_MM, 0), xlabel="along the runway (mm)", ylabel="across (mm)",
          title="contacts on the runway")
    c.set_aspect("equal")
    # frames
    picks = _qc_frames(d, cam_t, 8)
    frames = _read_frames(video, picks) if video else {}
    corners = np.array([[0, 0], [COLS, 0], [COLS, ROWS], [0, ROWS], [0, 0]], float) - 0.5
    oc = apply_h(H, corners)
    for i, f in enumerate(picks):
        ax = fig.add_subplot(gs[2, i % 4]) if i < 4 else None
        if ax is None:
            break
        img = frames.get(f)
        if img is not None:
            ax.imshow(img, extent=(0, img.shape[1] / scale, img.shape[0] / scale, 0))
        ax.plot(oc[:, 0], oc[:, 1], "c-", lw=.7)
        t = cam_t[f]
        F = rw.frame(int(round(t / rw.dt)))
        rr, cc = np.nonzero(F)
        q = apply_h(H, np.c_[cc, rr])
        ax.scatter(q[:, 0], q[:, 1], s=2, c="yellow", marker="s", alpha=.6)
        on = d[(d.t_on <= t) & (d.t_off >= t)]
        for _, r in on.iterrows():
            ax.scatter(r.x, r.y, s=60, facecolors="none", edgecolors=COLORS[r.paw], lw=1.5)
            ax.text(r.x + 4, r.y - 4, r.paw, color=COLORS[r.paw], fontsize=8, weight="bold")
        for key, col in (("hip_left", "#2ca02c"), ("hip_right", "#d62728"), ("shoulder", "w")):
            m = marker_at(P, names[key], [t], cam_t, lmin)[0]
            ax.scatter(*m, marker="x", c=col, s=25)
        lo = np.nanmin(oc, 0)
        hi = np.nanmax(oc, 0)
        ax.set(xlim=(lo[0] - 10, hi[0] + 10), ylim=(hi[1] + 40, lo[1] - 40), title=f"frame {f} ({t:.2f} s)")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def _qc_frames(d, cam_t, n):
    """Video frames with the most paws down, spread over the session."""
    if d.empty:
        return list(np.linspace(0, len(cam_t) - 1, 4).astype(int))
    paws = d[d.paw.isin(PAWS)]
    score = np.zeros(len(cam_t))
    for _, r in paws.iterrows():
        a, b = np.searchsorted(cam_t, [r.t_on, r.t_off])
        score[a:b] += 1
    picks = []
    for chunk in np.array_split(np.arange(len(cam_t)), 4):
        if len(chunk):
            picks.append(int(chunk[np.argmax(score[chunk])]))
    return picks


def _read_frames(video, frames):
    try:
        import cv2
    except ImportError:
        return {}
    cap = cv2.VideoCapture(str(video))
    out = {}
    for f in sorted(set(frames)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, img = cap.read()
        if ok:
            out[f] = img[:, :, ::-1]
    cap.release()
    return out


def video_width(video) -> int | None:
    try:
        import cv2
        cap = cv2.VideoCapture(str(video))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cap.release()
        return w or None
    except ImportError:
        return None


# ---------------------------------------------------------------------------------------------
# A session
# ---------------------------------------------------------------------------------------------
STEM_RE = re.compile(r"^(?P<stem>[^.]+)\.cam(?P<cam>\d+)")


def parse_tracking_name(path: Path) -> tuple[str, int | None]:
    m = STEM_RE.match(path.name)
    return (m["stem"], int(m["cam"])) if m else (path.name.split(".")[0], None)


def run_session(tracking, tactile, out_dir=None, video=None, homography=None, camera=None, dt=0.005,
                bridge=0.02, alternate=0.5, lmin=0.6, track_width=640, names=None, qc=True, mirror=False,
                video_size=(1920, 1080), blind_labels=None, gait=True, track=True, calibration=None,
                mass=None) -> dict:
    t0 = time.time()
    tracking, tactile = Path(tracking), Path(tactile)
    names = {**DEFAULT_NAMES, **(names or {})}
    stem, cam = parse_tracking_name(tracking)
    df, meta = load_tactile(tactile)
    cam = camera if camera is not None else (cam if cam is not None else int(meta.get("camera", 0)))
    cams = meta.get("cameras", {})
    if str(cam) not in cams:
        raise RuntimeError(f"camera {cam} has no timestamps in {tactile.name}")
    cam_t = np.asarray(cams[str(cam)]["frame_timestamps"], float)
    P = load_tracking(tracking, len(cam_t))
    n_track = len(next(iter(P.values()))[0])
    testes_from = names["testes"] if names.get("testes") in P else None
    sib = tracking.with_name(tracking.name[: -len(".fdlc.parquet")] + ".testes.fdlc.parquet") \
        if tracking.name.endswith(".fdlc.parquet") else None
    if testes_from is None and names.get("testes") and sib is not None and sib.is_file():
        # 122mq: estimate_testes.py's estimate beside the tracking, for a pose model without the testes
        te = load_tracking(sib, n_track)
        if "testes" in te:
            P[names["testes"]] = te["testes"]
            testes_from = str(sib)
    if abs(n_track - len(cam_t)) > 2:
        print(f"  note: {n_track} tracked frames, {len(cam_t)} camera timestamps; matching by frame number")
    rw = Runway(df, meta, dt=dt)
    contacts, pieces = find_contacts(rw, bridge=bridge)
    contacts["load_share"] = load_share(contacts, pieces)
    cop, load = rw.cop(cam_t)
    centre = trunk_centre(P, names, lmin)[: len(cam_t)]
    _, ef, _, _ = body_frame(P, cam_t, cam_t, names, lmin)
    # both smoothed over ~a stride, so the centre of pressure's swing from paw to paw averages out
    fps = 1 / np.median(np.diff(cam_t))
    min_load = 20 * int(meta.get("threshold", 700))
    cop_s = _nan_smooth(np.where((load > min_load)[:, None], cop, np.nan), 0.25 * fps)
    centre_s = _nan_smooth(centre, 0.25 * fps)
    reg = register(cop_s, load, centre_s, ef, min_load=min_load, mirror=mirror)
    H = reg["H"]
    H_floor = None
    if homography is not None:
        if isinstance(homography, (str, Path)):
            H_floor = load_homography(homography, video_size=video_size, track_width=track_width)
        else:
            H_floor = np.asarray(homography, float)
    d = assign(contacts, P, cam_t, H, names, lmin, alternate, path=cop_path(rw), dt=dt, H_floor=H_floor, gait=gait,
               track=track)
    weight = {}
    if calibration is not None:
        cal = load_calibration(calibration) if not isinstance(calibration, dict) else calibration
        g, over = board_grams(df, rw, cal)
        cg = contact_grams(pieces, rw, g, over)
        d["peak_g"], d["mean_g"] = d.contact.map(cg.peak_g), d.contact.map(cg.mean_g)
        bw = body_weight(mass, str(meta.get("rat", stem.split("-")[-3])), str(meta.get("date", stem.split("-")[-2]))) \
            if mass is not None else float("nan")
        if np.isfinite(bw):
            d["peak_bw"] = d.peak_g / bw
            cp, cv = cop_path(rw)
            weight = weight_check(g, over, rw, np.nan_to_num(np.linalg.norm(cv, axis=1)), bw)
    d.insert(1, "session", stem)
    d["col_mm"], d["row_mm"] = d.col * PITCH_MM, d.row * PITCH_MM
    d = d[["session", "contact", "paw", "confidence", "t_on", "t_off", "dur", "t_peak", "col", "row", "col_mm", "row_mm",
           "x", "y", "axial", "lateral", "forward_mm", "side_mm", "speed_mm_s", "moving", "area_mm2", "peak_load", "load_integral",
           "load_share", "gap", "part_of"] + [c for c in ("peak_g", "mean_g", "peak_bw") if c in d]]
    out_dir = Path(out_dir) if out_dir else tracking.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    base = f"{stem}.cam{cam}"
    info = {"session": stem, "camera": cam, "tracking": str(tracking), "tactile": str(tactile),
            "registration": {**{k: v for k, v in reg.items() if k != "H"}, "H": np.asarray(H).tolist(),
                             "maps": "runway (column, row) taxels -> tracking pixels, in the back markers' plane"},
            "floor": {"H": np.asarray(H_floor if H_floor is not None else H).tolist(),
                      "source": str(homography) if (homography is not None and H_floor is not None
                                                    and not isinstance(homography, np.ndarray)) else
                      ("given matrix" if H_floor is not None else "the markers' registration (no homography given)"),
                      "maps": "runway (column, row) taxels -> tracking pixels, on the floor; x, y and the paw markers"},
            "dt": dt, "bridge": bridge, "alternate": alternate, "likelihood_min": lmin, "markers": names,
            "weight_check": weight, "calibration": str(calibration) if calibration is not None else None,
            "testes_from": testes_from,
            "layout": {"rows": ROWS, "cols": COLS, "pitch_mm": PITCH_MM, "board_ids_left_to_right": list(LAYOUT)}}
    _write(d, out_dir / f"{base}.paws.parquet", info)
    Hf = H_floor if H_floor is not None else H
    pm = paw_markers(d, pieces, Hf, cam_t, dt)
    tr_name = tracking.name.replace(".fdlc.parquet", ".paws.fdlc.parquet") if tracking.name.endswith(".fdlc.parquet") \
        else f"{base}.paws.fdlc.parquet"
    _write(pm, out_dir / tr_name, info)
    if qc:
        scale = 1.0
        if video:
            w = video_width(video)
            scale = (w / track_width) if w else 1.0
        qc_figure(out_dir / f"{base}.paws-qc.png", d, reg, rw, Hf, P, cam_t, names, lmin, video=video, scale=scale,
                  title=stem)
    counts = d.paw.value_counts().to_dict()
    val = {}
    if blind_labels is not None:
        m = validate(d, blind_labels)
        m.insert(0, "session", stem)
        m.to_csv(out_dir / f"{base}.paws-validation.csv", index=False)
        val = {"labels": len(m), "correct": int(m.match.sum()), "accuracy": round(float(m.match.mean()), 3)}
    return {"session": stem, "status": "ok", "contacts": len(d), **{p: int(counts.get(p, 0)) for p in (*PAWS, "tail", "testes", "off", "?")},
            "residual_px": round(reg["residual_px"], 2), "px_per_mm": round(reg["scale_px_per_mm"], 4),
            "rotation_deg": round(reg["rotation_deg"], 2), "mirror": reg["mirror"], **val, **weight,
            "seconds": round(time.time() - t0, 1),
            "out": str(out_dir / f"{base}.paws.parquet")}


def _write(df: pd.DataFrame, path: Path, info: dict) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    t = pa.Table.from_pandas(df, preserve_index=False)
    t = t.replace_schema_metadata({**(t.schema.metadata or {}), META_KEY: json.dumps(info).encode()})
    tmp = path.with_name("." + path.name + ".part")
    pq.write_table(t, tmp)
    tmp.replace(path)


def read_paws(path) -> tuple[pd.DataFrame, dict]:
    """A ``.paws.parquet`` (or ``.paws.fdlc.parquet``) and its metadata (registration, settings)."""
    import pyarrow.parquet as pq
    t = pq.read_table(path)
    return t.to_pandas(), json.loads((t.schema.metadata or {}).get(META_KEY, b"{}"))


DEFAULT_NAMES = {"shoulder": "back_T4", "hip_left": "hip_left", "hip_right": "hip_right", "tail": "tail_V6", "testes": "testes",
                 "head_left": "head_left", "head_right": "head_right",
                 "trunk": ["back_T4", "back_T8", "back_L2", "back_L6", "back_V2", "hip_left", "hip_right"]}


# ---------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------
def find_partner(root: Path | None, stem: str, pattern: str) -> Path | None:
    if root is None:
        return None
    hits = sorted(Path(root).rglob(f"{stem}{pattern}"))
    return hits[0] if hits else None


LABEL_NAMES = {"FL": "LF", "FR": "RF", "HL": "LH", "HR": "RH"}       # TactileArena's → ours


def validate(d: pd.DataFrame, labels_csv) -> pd.DataFrame:
    """Compare with TactileArena's blind manual labels (``annotations/blind_labels/*.csv``: label
    FL/FR/HL/HR, start/end time on the plates' clock, centroid in 1-based runway taxels). Each label
    is matched to the contact on the floor during it nearest its centroid."""
    b = pd.read_csv(labels_csv)
    rows = []
    for _, r in b.iterrows():
        c = d[(d.t_on <= r.end_time) & (d.t_off >= r.start_time)]
        truth = LABEL_NAMES.get(str(r.label), str(r.label))
        if c.empty:
            rows.append((truth, None, np.nan, np.nan, r.start_time, np.nan))
            continue
        dist = np.hypot(c.col - (r.centroid_x - 1), c.row - (r.centroid_y - 1)).to_numpy()
        j = int(dist.argmin())
        rows.append((truth, c.paw.iloc[j], dist[j] * PITCH_MM, c.t_on.iloc[j] - r.start_time, r.start_time,
                     int(c.contact.iloc[j])))
    m = pd.DataFrame(rows, columns=["label", "paw", "distance_mm", "onset_diff_s", "t_label", "contact"])
    m["match"] = (m.paw == m.label) & (m.distance_mm <= 10)
    return m


def _session_time(tactile: Path, cam) -> str | None:
    """``20260211_200452`` from the session's video name (both cameras share it)."""
    try:
        fn = load_tactile_meta(tactile)["cameras"][str(cam)]["filename"]
    except (KeyError, TypeError):
        return None
    m = re.search(r"(\d{8}_\d{6})", str(fn))
    return m.group(1) if m else None


def find_blind_labels(folder, tactile: Path, cam) -> Path | None:
    ts = _session_time(tactile, cam)
    hits = sorted(Path(folder).rglob(f"*_camera_?_{ts}_blind_*.csv")) if ts else []
    return hits[0] if hits else None


def find_homography(folder, tactile: Path, cam) -> Path | None:
    """TactileArena names a recording's homography after its video: ``…_camera_1_20260211_200452_homography.mat``."""
    try:
        meta = load_tactile_meta(tactile)
        fn = meta["cameras"][str(cam)]["filename"]
    except (KeyError, TypeError):
        return None
    hits = sorted(Path(folder).rglob(f"*{Path(str(fn)).stem}_homography.mat"))
    return hits[0] if hits else None


def load_tactile_meta(path) -> dict:
    import pyarrow.parquet as pq
    return json.loads((pq.read_schema(path).metadata or {}).get(b"tactile_grid", b"{}"))


def _job(kw):
    try:
        return run_session(**kw)
    except Exception as e:     # one bad session doesn't stop the rest
        return {"session": parse_tracking_name(Path(kw["tracking"]))[0], "status": f"failed: {e}"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__[__doc__.index("Usage"):])
    ap.add_argument("tracking", nargs="+", help="FreeDLC tracking files (*.fdlc.parquet) or folders of them")
    ap.add_argument("--tactile", help="the session's tactile-grid parquet (one tracking file)")
    ap.add_argument("--tactile-root", help="find each session's *.tactile-grid.parquet under here")
    ap.add_argument("--video", help="the session's video, for the QC figure (one tracking file)")
    ap.add_argument("--video-root", help="find each session's <stem>.camN.mp4 under here, for the QC figure")
    ap.add_argument("--out", help="write here instead of beside each tracking file")
    ap.add_argument("--homography", help="the floor's registration for one session: TactileArena's "
                    "*_homography.mat, or a 3x3 matrix (.npy/.json/text) mapping runway (column,row) → tracking px")
    ap.add_argument("--homography-dir", help="TactileArena's annotations/homographies/: each session's is found by "
                    "its video's name")
    ap.add_argument("--blind-labels", help="TactileArena's annotations/blind_labels/: check the paws against them")
    ap.add_argument("--annotations", help="TactileArena's annotations/ folder: its homographies/, blind_labels/ "
                    "and mass.csv")
    ap.add_argument("--calibration", help="TactileArena's data/calibration_0_450/calibration_0_450.json: loads in "
                    "grams, and the body-weight check (with --mass or --annotations)")
    ap.add_argument("--mass", help="TactileArena's annotations/mass.csv: the rats' weights by day")
    ap.add_argument("--no-track", action="store_true", help="don't track the four paws through the session; "
                    "label per limb pair and walking bout instead")
    ap.add_argument("--no-gait", action="store_true", help="with --no-track: without the walking sequence")
    ap.add_argument("--video-size", default="1920x1080", help="the full video's size, for the .mat homographies")
    ap.add_argument("--mirror", choices=("no", "yes", "auto"), default="no",
                    help="the camera's view mirrored against the runway? no for TactileArena (default); auto tries both")
    ap.add_argument("--camera", type=int, help="the camera the tracking is from (default: from its name)")
    ap.add_argument("--dt", type=float, default=0.005, help="time bin (s), default 0.005")
    ap.add_argument("--bridge", type=float, default=0.02, help="link a contact across this much off-time (s)")
    ap.add_argument("--alternate", type=float, default=0.5, help="contacts within this (s) alternate sides")
    ap.add_argument("--likelihood", type=float, default=0.6, help="marker likelihood to trust, default 0.6")
    ap.add_argument("--track-width", type=int, default=640, help="the tracked video's width (default 640)")
    ap.add_argument("--shoulder", default=DEFAULT_NAMES["shoulder"])
    ap.add_argument("--hip-left", default=DEFAULT_NAMES["hip_left"])
    ap.add_argument("--hip-right", default=DEFAULT_NAMES["hip_right"])
    ap.add_argument("--tail", default=DEFAULT_NAMES["tail"])
    ap.add_argument("--testes", default=DEFAULT_NAMES["testes"], help="the testes' marker, if tracked: contacts on it are "
                    "'testes', not a paw (default: testes)")
    ap.add_argument("--head-left", default=DEFAULT_NAMES["head_left"], help="the left side's head marker (fore paws)")
    ap.add_argument("--head-right", default=DEFAULT_NAMES["head_right"])
    ap.add_argument("--trunk", nargs="+", default=DEFAULT_NAMES["trunk"])
    ap.add_argument("--no-qc", action="store_true", help="skip the QC figures")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true", help="redo sessions that already have a .paws.parquet")
    a = ap.parse_args(argv)

    files: list[Path] = []
    for t in a.tracking:
        p = Path(t)
        files += sorted(p.rglob("*.fdlc.parquet")) if p.is_dir() else [p]
    files = [f for f in files if not f.name.endswith((".paws.fdlc.parquet", ".testes.fdlc.parquet", ".runway.fdlc.parquet"))]
    if not files:
        print("no tracking files found", file=sys.stderr)
        return 2
    if (a.tactile or a.video) and len(files) > 1:
        ap.error("--tactile/--video name one session's files; for several, use --tactile-root/--video-root")
    if a.homography and len(files) > 1:
        ap.error("--homography is one session's; for several, use --homography-dir")
    vw, vh = (int(v) for v in a.video_size.lower().split("x"))
    mirror = {"no": False, "yes": True, "auto": None}[a.mirror]
    names = {"shoulder": a.shoulder, "hip_left": a.hip_left, "hip_right": a.hip_right, "tail": a.tail, "testes": a.testes,
             "trunk": a.trunk,
             "head_left": a.head_left, "head_right": a.head_right}
    jobs, results = [], []
    for f in files:
        stem, cam = parse_tracking_name(f)
        tac = Path(a.tactile) if a.tactile else find_partner(a.tactile_root, stem, ".*tactile-grid.parquet")
        if tac is None or not tac.is_file():
            results.append({"session": stem, "status": "skipped: no tactile-grid file found"})
            _report(results[-1])
            continue
        vid = Path(a.video) if a.video else (find_partner(a.video_root, stem, f".cam{cam}.mp4") if cam is not None else None)
        out_dir = Path(a.out) if a.out else f.parent
        if not a.overwrite and (out_dir / f"{stem}.cam{cam}.paws.parquet").exists():
            results.append({"session": stem, "status": "skipped (exists)"})
            _report(results[-1])
            continue
        hom = a.homography
        cam_ = cam if a.camera is None else a.camera
        hdir = a.homography_dir or (Path(a.annotations) / "homographies" if a.annotations else None)
        if hdir:
            hom = find_homography(hdir, tac, cam_)
            if hom is None:
                print(f"{stem}: no homography in {hdir} for its video; using the markers' registration")
        bdir = a.blind_labels or (Path(a.annotations) / "blind_labels" if a.annotations else None)
        blind = find_blind_labels(bdir, tac, cam_) if bdir else None
        jobs.append(dict(tracking=f, tactile=tac, out_dir=a.out, video=vid, homography=hom, camera=a.camera, dt=a.dt,
                         bridge=a.bridge, alternate=a.alternate, lmin=a.likelihood, track_width=a.track_width,
                         names=names, qc=not a.no_qc, mirror=mirror, video_size=(vw, vh), blind_labels=blind,
                         gait=not a.no_gait, track=not a.no_track, calibration=a.calibration,
                         mass=a.mass or (Path(a.annotations) / "mass.csv" if a.annotations else None)))
    if a.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            for r in ex.map(_job, jobs):
                results.append(r)
                _report(r)
    else:
        for j in jobs:
            r = _job(j)
            results.append(r)
            _report(r)
    checked = [r for r in results if "labels" in r]
    if checked:
        n_l, n_c = sum(r["labels"] for r in checked), sum(r["correct"] for r in checked)
        print(f"blind labels, {len(checked)} sessions: {n_c}/{n_l} right ({n_c / n_l:.1%})")
    n_ok = sum(r["status"] == "ok" for r in results)
    n_fail = sum(r["status"].startswith("failed") for r in results)
    print(f"{n_ok} done, {len(results) - n_ok - n_fail} skipped, {n_fail} failed")
    if len(results) > 1:
        summary = Path(a.out or files[0].parent) / "paws_summary.csv"
        summary.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(results).to_csv(summary, index=False)
        print(f"summary: {summary}")
    return 1 if n_fail else 0


def _report(r: dict) -> None:
    if r["status"] != "ok":
        print(f"{r['session']}: {r['status']}")
        return
    v = f"; blind labels: {r['correct']}/{r['labels']} right ({r['accuracy']:.0%})" if "labels" in r else ""
    if "body_g" in r:
        v += (f"; weight {r['body_g']:.0f} g: standing {r['standing_s']:.0f} s, past the calibration "
              f"{r['standing_over_range']:.0%}, else reads {r['standing_bw']:.0%} of it")
    print(f"{r['session']}: {r['contacts']} contacts (LF {r['LF']}, RF {r['RF']}, LH {r['LH']}, RH {r['RH']}, "
          f"tail {r['tail']}" + (f", testes {r['testes']}" if r.get("testes") else "") + f", off-body {r['off']}, "
          f"? {r['?']}); registration {r['residual_px']} px, "
          f"{r['px_per_mm']} px/mm, {r['rotation_deg']}°{' mirrored' if r['mirror'] else ''}{v}; {r['seconds']} s")


if __name__ == "__main__":
    sys.exit(main())
