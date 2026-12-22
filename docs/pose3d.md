# 3-D pose (patch 122kf)

The **3-D** tab (after Preprocessing) turns 2-D labels into 3-D marker
positions in millimetres, from one overhead camera or two synchronised
cameras, and smooths them with a 3-D Kalman filter. The same steps are
available as `mufasa-pose3d` on the command line and as
`mufasa.pose3d` in Python. Results open in the 3-D viewer
(`mufasa-view3d`, the feature viewer's **3-D…** button, or the tab's
**3-D viewer** section).

```
2-D labels (sources/pose/) ─┐
Kalman v2 run (fills gaps) ─┼─► 3-D inference ─► 3-D Kalman smoothing ─► derived/pose3d/<run>/<video>_3d.parquet
camera (sources/calibration/)┘
```

World frame: millimetres, floor at `z = 0`, `z` up, origin at the box
floor centre (when calibrated from the box).

## 1. Camera calibration

**From the box (one image).** *Mark box…* shows the median of frames from
the chosen video (the animal disappears). Click the four floor corners,
then several points along each vertical edge where two walls meet
(*Next edge* between edges; right-click undoes). Enter the floor length
and width, the wall height and the camera height above the floor.

* The wall-corner edges meet directly below the camera; that point is
  the principal point. Without them the image centre is used.
* A straight-down camera sees the floor's true shape. If the entered
  length and width do not match the marked floor's shape, the one chosen
  under *If they disagree, trust* is kept and the report says so.
* Marks and the floor fix the scale at the floor but **not the camera
  height** — measure it.

**Walls that flare outward (122lq).** Many cages are wider at the top. *Walls flare outward*
(`calibrate-box --wall-tilt DEG`) gives the angle. *fit from the corner edges*
(`--wall-tilt auto`) estimates it from three or more marked corner edges (straight-down
camera).

* Flaring walls' corner edges do not meet below the camera. For a floor corner `q` the edge
  runs from `q` along `(q − p) + f·tan(tilt)·σ` (σ: the corner's outward signs, `f` the focal
  length in px). So the point below the camera, `p`, is fitted with the flare.
* The report gives the flare, the edges' fit with and without it, and where vertical walls would
  have put the camera.
* The camera keeps the flare (`[camera.box] tilt_deg`), and so does every 3-D file inferred with
  it (`box_tilt_deg`).
* 3-D inference's wall limits widen with height by `z · tan(tilt)`, in both the SciPy and the
  GPU solvers. A head rearing against a flaring wall is no longer pushed inward.
* The 3-D viewer draws the box flaring.
* A synthetic box flaring 12°: fitted 12.0°, the point below the camera 0.3 px off (vertical
  walls: 2.0 px).
* K7's marks: about 7°, and the edges' fit improves from 7.3 to 5.0 px rms. Without a lens
  calibration that is rough, since lens distortion bends the edges too. If the angle is known,
  give it.

**With a checkerboard (lens).** Give a video or image folder of a
checkerboard (inner corners, square size). The lens (focal length,
distortion) is calibrated (adapted from rpimocap), then the camera pose —
including its height — is solved from the four floor corners.

Cameras are saved as `sources/calibration/camera_<name>.toml`; a video
uses `<video>.camera.toml`, else `camera_<first part of its name>.toml`
(`camera_K7.toml` for `K7_cam_…`), else `camera.toml`, in any letter case.
A video with none shows *(no camera)*. The line under the list names the files
it looked for and the camera files the folder has (patch 122la).

## 2. 3-D inference — one camera

One camera gives each label only a line of sight. Depth comes from body
models; every label stays on its own line of sight, so the 3-D pose
lands on the 2-D labels.

1. **Rigid head.** The outline of the five head labels is learned from
   the session (structure from motion over confident frames: all five
   above 0.95; when fewer than 50 frames are, as with a model less sure
   of the head, the 300 most confident with all five above 0.8, patch
   122mm); its size is the ear-to-ear distance (*Ear-to-ear distance*,
   default 36 mm).
   How far the nose and the top of the head sit below the ear line
   cannot be seen from above, so it is fixed
   (`MonoConfig.head_template_z`; default nose −18.4 mm, top of head
   −4.7 mm, from the K7 head that matched Rat7M) — learning it freely
   lets the fit trade head pitch against height. All frames are fitted
   together with the box limits, a modest head-roll prior and smooth
   motion. The walls tolerate labels up to *Wall tolerance* (20 mm)
   beyond them: the box is only as accurate as the calibration and the
   entered size, and a hard wall pushes heads up along their lines of
   sight (on K7 by about 20 mm at the median).
2. **Trunk heights from Rat7M.** From head height, head pitch and the
   overhead head-to-hips distance, the heights of the shoulders, mid-back,
   lumbar spine and hips are looked up in Rat7M motion capture
   (k-nearest neighbours; 5–9 mm median error on an unseen rat). *Body
   size vs Rat7M* scales the lookup for smaller or larger animals.
3. **Pelvis.** `back_V2`→`back_L6` is pitched to the Rat7M lumbar angle
   (about 25° walking, about 60° rearing).
4. **Spine chain.** The back labels between pelvis and head are refitted
   as one chain: heights stay near the Rat7M values, bends are pulled to
   the Rat7M hump for that head height, backward bends beyond the Rat7M
   95th percentile are penalised, the neck bends within the Rat7M range.
   * **Rearing** (patch 122my; `mufasa.pose3d.rear_back`). With the shoulders
     raised, the whole back, `back_V2` and `back_L6` too, is solved again as
     one smooth curve: each stretch as long as in this rat with its shoulders
     low (±10 %), the slope changing evenly and not hollow, the tail base
     20–75 mm high (× the rat's size, its hind paws are on the floor), near
     the earlier heights and smooth in time. Before, the steep pelvis and the
     chain met in a kink, with `back_L2` too low: over 72 recordings the loin
     was hollow by more than 15° in 28 % of the raised frames, now 10 %. Frames with
     the shoulders low do not change. *MonoConfig.smooth_raised_back* turns it off.
5. **Tail.** Each tail label hangs as low as possible on its line of
   sight without the tail stretching (lengths measured from the session).

6. **Unsure labels on the body** (patch 122mz; `mufasa.pose3d.model_fill`).
   Each label has a trust from its probability: none at 0.3 and below, full
   from 0.8. The drawn rat's body is fitted to the labels by their trust,
   what no trusted label shows is held to the posture before and after,
   and an unsure label goes to its place on that body, joined to its sure
   track at both ends. Sure labels do not move. If the whole rat is lost,
   the body is carried over up to 0.5 s; longer gaps stay as they were.
   `<label>_from_model` says how much of a label is the model's (0–1);
   `<label>_likelihood` stays the tracking's. The 3-D viewer weighs labels
   the same way. `mufasa-pose3d infer --no-model-fill` turns it off.

   Where the body is far off the labels it does have (25 to 45 mm), the
   model is not believed and the label stays on the line between its
   confident frames, as before.

   Checked by hiding sure labels on ten recordings (1000 frames each) and
   placing them again; mean distance from where they were, the straight
   line used before against the model:

   | Gap | Rat mostly still | Rat walking |
   |---|---|---|
   | 8 frames | 4.4 → 3.7 mm | 19.9 → 18.5 mm |
   | 20 frames | 8.6 → 7.0 mm | 18.4 → 14.2 mm |
   | 45 frames | 11.7 → 8.6 mm | – |

   The back and the hips gain most when walking. The head's turn cannot be
   seen without its labels and stays the least certain (15–20 mm walking,
   median). On a still rat the median for 20 frames is 1.4 mm worse.

**Anatomical limits** (*anatomical limits (virtual rodent)*, on by
default; patch 122kr). DeepMind's virtual rodent — a rat skeleton with
every joint's range and a skin, from dm_control (Merel et al. 2020;
Apache 2.0) — sets what the body can do:

* **Heights.** For each head and trunk label, the highest it can be (the
  rat rearing on its hind paws, every joint within range) and the lowest
  (no part of the body below the floor), scaled to this rat with 10%
  slack. The head is moved along its lines of sight into its range — it
  is scaled about the camera, so it still lies on its labels — and the
  trunk labels are kept within theirs, before and during the spine chain.
  A head placed far too high usually means the ear labels came too close
  together (the head turned or seen end-on).
* **Spine bends.** The up/down bend of the lumbar region (`back_V2`→`back_L6`
  against `back_T8`→`back_T4`) and of the neck (`back_T8`→`back_T4`
  against `back_T4`→`head_back`) stay within the model's range (5° slack),
  as hard limits in the spine chain, in frames where every spine segment
  points forward from overhead. Where one points backwards (labels stacked
  above each other, as when rearing or with the head over the shoulders —
  about a third of K7's frames) an up/down bend cannot be measured from one
  camera and is left to Rat7M, which still sets the typical shape.
* **Size.** *Body size vs virtual rodent* (auto): the length of the back
  (`head_back` → `back_V2`, overhead) in confident frames with the head
  low, against the model's.

The report (`anatomy`) gives the size, the frames whose head was lowered or
raised, the trunk labels moved per label, and frames still outside the
bend ranges. The limits are worked out once by
`scripts/build_virtual_rodent_limits.py` into
`mufasa/assets/models/pose3d/virtual_rodent/virtual_rodent_limits.json`;
`mufasa.pose3d.rodent_model` reads the model (forward kinematics and
skinning, NumPy only).

Low-confidence 2-D labels (below 0.9) are replaced by a Kalman v2 run
(*fill from Kalman v2 run*) or interpolated.

Marker names and the mapping of a project's spine labels onto the Rat7M
chain are in `mufasa.pose3d.mono.MonoConfig` (defaults: the 15-marker rat
skeleton).

## 3. 3-D inference — two cameras

Files whose names differ only by a token (e.g. `camA` / `camB`) are
paired; each camera needs its own camera file. Labels are triangulated
(linear DLT on undistorted pixels) and gated by likelihood and
reprojection error.

## 4. 3-D Kalman smoothing

Constant-velocity Kalman filter with Mahalanobis outlier gating and a
backward (Rauch–Tung–Striebel) pass, per marker. For single-camera runs
the measurement noise lies mostly along the line of sight (*Noise along
the ray* vs *across the ray*), so smoothing evens out depth while points
stay on their labels. Runs inside 3-D inference (checkbox) or on an
existing run (*3-D Kalman smoothing* section, new run).

The Kalman smoother has no body: each label is smoothed on its own. Bones can stretch, a
joint can bend the wrong way, and two labels swapped for a few frames go unseen.

### Smoothing with the body (`--model`)

```
mufasa-pose3d smooth K7_3d.parquet --out K7_3d_body.parquet --model [--joints-out K7_joints.parquet]
mufasa run smooth K7_3d.parquet --out K7_3d_body.parquet --model
```

The labels are explained by the virtual rodent (`mufasa/biomech/smoother.py`; needs
`mufasa[biomech]`):

1. Its label sites are calibrated on 400 frames (STAC, as for the dynamics), and every joint is
   fitted frame by frame.
2. Then stretches of 150 frames are re-solved together:
   * the labels (σ 8 mm), robustly: a label far off the body hardly pulls on it (Cauchy weights,
     2.5 σ), so a swap or a wild label does not drag the body;
   * every joint's and the root's motion smooth (second differences, σ 0.03 rad a frame²);
   * a weak pull to the stance, every joint within its range;
   * the paws above the floor.

Out come:

* the model's labels in every frame, gaps filled, on a body whose bones keep their lengths;
* for each label, its distance from the body (`<label>_model_mm`);
* a flag where it disagreed (`<label>_flag`: more than 4 σ off and 3× its own median): an
  outlier or a swap;
* the joint angles, if asked for (`q_<joint>_deg`, the root's position and orientation).

A synthetic rat, its labels with 3 mm noise, a 12-frame gap, the hips swapped for 10 frames and
one wild label (`tests/smoke_122lm_skeletal_smoother.py`):

* the body's labels sit 1.4 mm from the truth, against 4.7 mm for the noisy labels and 4.2 mm
  for the per-marker Kalman;
* the head's distances are constant;
* the gap is filled within 2.6 mm;
* the swap and the wild label are flagged, with nothing else flagged.

On K7, 3000 frames:

* the labels sit 12 mm from the body (median). The head's sit 2–5 mm away; the back's 8–19 mm
  (the model's spine is not the labeller's); the tail's 27–45 mm (it bends more than the
  model's tail).
* The labels' frame-to-frame acceleration falls from 1.4 to 0.6 mm/frame² (the Kalman's: 1.3).
  The hips' distance apart varied by 6.6 mm (sd); it is now constant.
* 3.2 % of labels are flagged, most often head_right (13 %) and head_nose (9 %): likely
  left/right confusions in the 2-D labels.
* 0.055 s a frame: about 1.7 hours for K7's 108 000 frames on one core.

**Size.** The body's size comes from an animal file, or `--mass-g` (the cube root of the weight over
the model's, patch 122mp), or else from the nose to the tail's base. That last fails where `back_V2`
is misplaced (TactileArena's rat1: 0.75× against 1.05× from its 385 g).

**Refining labels with the body** (patch 122mp; `scripts/body_model_refine.py`). One round per
session: the tracking with the labels made so far in a FreeDLC project laid over it (likelihood 1),
the single-camera 3-D of the markers the body has, the body fitted to it (sized from the rat's
weight), and the body's markers projected back into the image. A marker disagrees where it sits
past 10 mm (at the floor's scale) or 2.5× its own median distance from the body, whichever is larger.
The round proposes, in the video's pixels, for `fdlc import labels … --propose`:

* on labelled frames, each labelled marker the body disagrees with, at the body's place (a label
  error, a left/right swap, or the body wrong there: decided in napari);
* new frames where the tracking and the body disagree most, spread over the session.

Markers the body lacks (`testes`, the paws) stay as labelled. Each round starts again from the
tracking with the labels as they are, so the body never feeds on its own output. Outputs per
session: the body (3-D and in the image, for `fdlc import run`), the proposals, a review table, a
summary per marker, a figure, and the import commands. On TactileArena's rat1 (2638 frames, 4 min on
one core), with 30 frames' labels and the hips swapped on 5 of them, the 5 swapped `hip_right` labels
went to review at 38–45 mm off; `hip_left` sits 30 px off the body in that session (its threshold
followed), so its swaps did not stand out.

**Sweeping with the body's momentum** (patch 122mr; `mufasa.biomech.sweeps`, `body_model_refine.py
--method sweeps`). The virtual rodent is carried from frame to frame at the velocity it had (an
extended Kalman filter over every joint and the root), once forwards and once backwards. Each label is
tested against the prediction before it is used: one the body's motion cannot reach is rejected on its
own, and the body goes on with the other labels and its momentum. A left/right pair (hips, ears) that
fits the prediction crossed is a swap, and that sweep goes on with the pair crossed back. A 3-D label
from one camera is trusted across the line of sight more than along it. Hip and other skin-slip labels
get twice the uncertainty: in high-speed X-ray of rats, skin-marker hip and knee angles are up to about
30–40° off the bones (Bauman & Chang 2010; Eftaxiopoulou et al. 2014).

The sweeps are better at finding bad labels than at placing the body, so by default the windowed fit
places the body. It works on the labels the sweeps kept, with the swaps crossed back.
`sweep_pose3d(..., estimate="sweeps")` fuses the two sweeps instead. On a synthetic walk this is the
most accurate, but it lags a real rat's head and tail at 30 fps.

Results on TactileArena's rat1:
* **Planted errors (900 frames, labels moved 30–80 mm, hips swapped).** The sweeps followed by the
  windowed fit found 93 % of the planted labels; the windowed fit alone found 70 %. The body ended up
  nearer the truth.
* **The refine round (2638 frames, 4 min).** All 5 frames with swapped hips went to review, both hips
  on each and marked as swaps. The windowed fit alone had sent only `hip_right`.

## 5. Heights and the floor

A single camera sees heights worst near the floor, where a few pixels
along the line of sight are many millimetres of height. Patch 122le adds a
last step to every 3-D run, after the Kalman smoothing: each label is kept
within the height range the virtual rodent allows it (`head_nose`, the
ears, the back and the hips, scaled to the animal, plus 10 %) and **never
below the floor (z = 0)**. Labels the model has no range for, and
two-camera runs, are kept above the floor only.

* A single-camera label moves **along its camera ray**, so it still
  reprojects onto its 2-D label. Without a camera it moves straight up or
  down.
* The head moves as one: if any head label would go under the floor or out
  of its range, the whole head slides along the rays. The floor wins when
  the ranges disagree. Before, only the ears' mean height was checked, and
  K7's nose went under the floor in 5 % of frames.
* `<marker>_z_fixed` marks the frames moved; the report's `heights_fixed`
  counts them per marker.
* The form's 3-D smoothing applies it after smoothing too.

Files made before this need no rerun of 3-D inference:

```
mufasa-pose3d heights K7_3d.parquet --out K7_3d_h.parquet [--scale 1.17] [--model none] [--camera camera.toml]
```

It takes the camera and the scale from the file (the scale otherwise from
nose to tail base). On K7 it moved the nose in 4.7 % of frames, `head_back`
in 1.6 % and `back_T4` in 0.8 %.

## Recording what is shown (122lt)

**Record** in the feature viewer, and in the 3-D viewer's own window, saves every panel shown as
one picture per video frame, laid out as on the screen. That includes the video (with its overlays
and the JPDF beside it), the 3-D view, the 3-D viewer's JPDF, and the feature traces and
histograms. Toolbars and lists are left out.

* It is drawn at the video's own resolution: the video panel holds the video's pixels, and the
  other panels are drawn again at that scale, so they stay sharp.
* A panel hidden while recording is left out of later frames.
* Resizing the window keeps the recording's size.
* *All panels* off (feature viewer) records the video picture alone, as before.
* Recordings go under `derived/frames/annotated/`; the frames go under `derived/frames/extracted/`.

### The camera animation renders every panel too (122lu)

In the 3-D viewer's *Animation*, **Render video…** with **All panels** (on by default) plays the
viewer through the camera path. Each frame holds every panel shown, laid out as on the screen:

* the 3-D view, moving along the path;
* the video at that frame;
* the JPDF;
* the feature traces and histograms;
* inside the feature viewer, its own traces and histograms as well.

The width sets the 3-D view's width, and the rest follows the window. The view and frame are put
back afterwards. With *All panels* off, it renders the 3-D view alone at width × height (and
*Video below*), as before. `mufasa-pose3d render-animation`, which runs without the GUI, renders
that way too.

## Narrow windows (122ls)

The tool rows of the 3-D viewer and the feature viewer, and the playback controls, wrap onto more
rows when a window is narrowed. A window can be made as narrow as its widest control, instead of
as wide as all its controls in one line. The 3-D viewer's window with the features and the JPDF
open narrows to about 550 px.

## Which video the 3-D viewer shows (122lr)

The tab's **3-D viewer** section lists, by default, every 3-D file in the project: the 3-D runs
(`derived/pose3d/`), imported motion capture (`sources/pose3d/`) and those `mufasa run` wrote
beside the 2-D labels (`sources/pose/`). It leaves out the gait, dynamics and joint files written
beside them. Each opens with the video it was made from, found by name: the video whose name the
3-D file's name begins with, or its 2-D labels' name (`K7_cam.mp4` for
`K7_camDLC_resnet50…_3d.parquet`). The longest such name wins, so `K7_cam_2…` goes with
`K7_cam_2.mp4`. Videos are looked for beside the file and in the project's videos, subfolders
included. The section shows which video it found.

* Choose a video to list only its 3-D files.
* Choose *(no video)* for motion capture alone.
* In the viewer, **Video…** shows another video (or one, when none was found).
* `mufasa-view3d --pose X_3d.parquet` finds the video the same way; `--no-video` leaves it out.

## The viewers' windows, histograms and features (122lp)

The feature viewer (*Feature Visualization* → *Open with video*) and the 3-D viewer each open in a
window of their own, not docked in the workbench.

* **Histograms.** Beside each feature's trace, on the same row, is its distribution over the
  trace's range:
  * the whole video (filled);
  * the window around the current frame (outline);
  * each behaviour's frames (dashed);
  * the current value (red).

  Click a bin to move to the next frame with a value in it. *Histograms* shows or hides them.
* **3-D beside the video.** In the feature viewer, *3-D…* shows the video's 3-D view beside the
  video, in the same window and on the same playback. Press it again to hide it. The
  reprojection overlay stays with the 3-D viewer's own window (the feature viewer's video has its
  own overlays).
* **Features in the 3-D viewer.** *Features* lists the numbers that go with the 3-D file, by
  frame:
  * the file's own (`3d:`): pelvis pitch, spine length, each marker's height;
  * the gait file beside it (`gait:`): speed, paw contacts and loads, the sections' momentum;
  * the dynamics file (`dynamics:`): joint angles and torques, ground forces, muscle activations
    and forces, the residual;
  * the joint angles saved by `smooth --model --joints-out <video>_joints.parquet` (`joints:`).

  Filter the list and tick up to 12; they show as traces with histograms, following the playback.
  A click in them moves it.
* **JPDF beside the 3-D view.** In the 3-D viewer, *JPDF* puts the joint density of two of those
  numbers to the right of the volume:
  * the density over this video's frames (grey, log scale);
  * the current frame's point (red);
  * its recent path, a fading trail of *Trail* frames.

  Choose x and y from the same list (typing filters it). In the feature viewer, the project
  features' JPDF stays beside the video (*JPDF beside the video*), pooled over every video.

## The 3-D viewer: video in the 3-D view

With a camera in the file (every 3-D inference run has one) and a video,
*Video in 3-D* draws the current frame on the floor of the volume, mapped
through the calibration — undistorted first when the lens has distortion.
Markers on the floor sit on their image in every view; raised markers
(head, back) show their height as parallax away from the camera.

**Camera** renders through the calibration itself: the frame fills the
view as recorded and every marker sits on the animal whatever its height.
Wheel zooms and right-drag pans without losing the alignment; left-drag
orbits away from it (press *Camera* to return). *Top* looks straight down
on the floor; the video under it is then a map of the box.

The opacity box sets how strongly the video shows; *Video panel* hides the
separate picture below (its playback controls stay). *Reprojection* still
draws the 3-D markers on that picture — now with the lens distortion
applied, so they also line up on distorted videos.

## The 3-D viewer: view options and models

*View & models* (patch 122kv) opens a panel below the volume.

**View.**
* Markers on or off, and their size.
* Marker names, the skeleton, the floor grid and an x/y/z gizmo.
* Perspective or orthographic projection, and the field of view.
* The background: the theme's, dark, light, black or white.

**Models.** Models are drawn in the volume. Each has a style (solid,
transparent, wireframe or points), an opacity and a colour, and can be
hidden by unticking it.

* *Virtual rodent* adds the built-in rat (DeepMind's virtual rodent; see
  *Anatomical limits*). *Load…* takes a body-model rig (`.rig.npz` from the
  Body model tab). Either is **posed to the 3-D markers** of each frame,
  using the markers it shares with the model (the rat's labels):
  * heading and position, and the rig's posture values within their
    limits, by least squares;
  * scaled to the animal's size: the back's length seen from above,
    against the model's.

  A frame is posed shortly after it is shown, starting from the nearest
  posed frame. *Fit all frames* poses all of them up front, for smooth
  playback. The panel shows the marker error.
  * **The back on the skin** (patch 122my). The virtual rodent's size is
    the rat's back, tail base to head with the shoulders low, against
    188.5 mm for a rat of size 1 (72 recordings of weighed rats, 6 %
    spread). Its spine starts at the length that fits that back, and the
    back's labels sit on the skin's midline at this rat's own spacing. They
    count double in the fit, the thorax bends (three joints, ±25° up/down),
    and belly and chest may flatten by 12 mm on the floor. On four
    recordings the back's labels were 33 mm (rearing), 16 mm (between) and
    20 mm (low) off the skin points they mark, now 10, 7 and 9 mm. The fit
    also knows the muzzle: a lowered head used to touch the floor and lift
    the whole body off its labels. Planted paws are further from the
    gait's footfalls, 10–12 mm (median, two recordings) against 6 mm.
* *Load…* also takes a mesh (`.obj`, `.stl` ASCII or binary, `.ply` ASCII
  or binary): an arena, a nest, objects. It is placed with a scale (e.g.
  1000 for a mesh in metres), a turn about the vertical and an offset in
  x, y and z. Meshes over 20,000 faces are simplified.

**Real time (patch 122ky).**
* *GPU* (View): the models are drawn with OpenGL 3.3, into an off-screen
  picture with a depth buffer and smoothed edges, laid under the markers.
  The shader projects exactly as the viewer does, in every view, so models
  stay on the markers. Solid models hide what is behind them, faces and
  models alike. Without OpenGL (no driver, a remote session), the models
  are drawn on the CPU as before, and the panel says why.
* Posing: *Fit all frames*, and *Fit in the background* when a rig is
  added, pose the rig to every frame in a background thread. A small batch
  around the frame shown comes first, then batches of 2048 frames, always
  the batch nearest the frame shown, so playback catches up. The batches
  run in PyTorch, on a CUDA GPU when there is one:
  * the same unknowns, terms and cold starts as the per-frame fit;
  * every 8th frame from all cold starts, the frames between from the
    nearest solved frame;
  * a last pass from neighbouring frames.

  On K7 this gives the same marker error as the per-frame fit, at 28 ms a
  frame on a 2-core CPU against 220 ms. While it runs, the viewer shows the
  nearest posed frame instead of fitting frames itself. *Fit all frames*
  again stops it.
* The spine goes from hunched to stretched (122lg). Lumbar bending is
  ±15° per joint: the virtual rodent's 90° of flexion, which the rig had
  swapped with its extension. A `stretch` value (−0.3…+0.4 a frame)
  slides the lumbar and cervical joints along the spine, so the model is
  0.8× to 1.27× its length from nose to tail base. On K7 the model's
  length now follows the animal's, and the stretched frames' marker error
  fell from 34 to 26 mm (see *Length* in docs/bodymodel.md).
* **The legs** (patch 122lh): the virtual rodent's legs bend by its own
  joints and within their ranges: hip (3 hinges), knee, ankle and toes;
  scapula (3), shoulder (2), elbow, wrist and fingers.
  * Without a gait file, each paw is planted on the floor below the body,
    as it stands in the model's stance (on its toes and fingers).
  * With a gait file loaded (*Load… → `<video>_gait.parquet`*), each stance
    paw stands at the gait's position, and each swing paw follows an arc
    from where it lifted to where it lands (6 mm high for forepaws, 8 mm
    for hindpaws, at the model's size; assumed).
  * Nothing of a leg goes under the floor, and a weak pull keeps each joint
    near its stance angle.
  * Consecutive frames are smoothed over time: solved, their angles
    smoothed (Gaussian, 1.5 frames), solved again pulled towards them.
    Solved alone, the worst joint's change of rate was 43° in one frame
    of ten on K7; smoothed, 8.6°.
  * *Bend the legs* (on by default) switches it off, back to the tucked
    stance. The background fit solves the legs too, at about 20 ms a frame.
  * On K7 while walking, stance paws are 2 mm from the gait's position
    (median) and swing paws 7 mm. One in ten is 20–30 mm off: its target
    is out of the leg's reach from where the fitted body put the hip or
    shoulder.
  * The model's size was the gait's until 122my (nose to tail base, 1.19× on K7),
    so the body and the gait agree. With the spine's stretch, the markers
    fit as well at that size: 26.5 mm, against 26.0 mm at the back
    path's 1.44×.

  This is stage 1 of a biomechanical model (then joint torques, muscle
  loads, simulation in MuJoCo). The angles are kept under the model's
  joint names (`hip_L_extend`, `knee_L`…; `PosedRig.legs`,
  `PosedRig.leg_names`) for those stages.
* The rig stays on top of the floor (122le). Before, the fitted mesh went
  under the floor in 97 % of K7's frames, by up to 10 cm. Mostly that was
  the legs and the tail. The rig's legs cannot bend (they keep the tucked
  stance), so when the spine flexes 3–5° a joint the forelimbs swing
  30–40 mm into the floor. Now:
  * **the trunk** (pelvis, spine, neck, head) never goes below the floor.
    The fit has a penalty for 37 *floor probes*, the lowest trunk vertices
    below z = 0, and after the solve the body is lifted by whatever trunk is
    still under the floor;
  * **the limbs and the tail** that reach the floor are drawn lying on it,
    as a flexed leg or a dragged tail would. They do not lift the body off
    its markers;
  * marker heights are clipped to the body's range before fitting, so old
    files pose sensibly too.

  The per-frame and batched fits do the same (`mufasa/pose3d/rig_floor.py`).
  On K7 the trunk never goes under the floor, and the marker error is
  28.7 mm (median; 27.1 before). Lifting the whole body instead cost 37 mm.
  The limbs or the tail reach the floor in 98 % of frames, 25 mm deep at
  the median. Legs that bend to the floor would need leg inverse
  kinematics, which the rig does not have yet.
* The viewer works out the volume's extent once. It was recomputed over
  every frame on each paint (0.4 s a paint on a 108,000-frame recording).
* The virtual rodent's mouth is closed. The skin was bound with the jaw
  open, wider than the jaw joint's range closes, so the stance pose sets
  the jaw at −40°, where the lips meet. Rigs exported from the Body model
  tab have it too. The cached built-in rig is rebuilt
  (`virtual_rodent_v2.rig.npz`).

A saved camera animation keeps the view options and the models, and
renders with them. On the command line:

```
mufasa-view3d VIDEO X_3d.parquet --model virtual_rodent --model arena.obj
```

## Gait: paws, weight distribution and the centre of mass

*Gait (paws from a body model)* on the 3-D tab (patch 122kw;
`mufasa-pose3d gait X_3d.parquet --out X_gait.parquet`) estimates where
the paws are, how the weight is shared between them, and the gait. It
works from the 3-D body markers alone: the paws are not labelled, so they
are inferred from what the body can do.

### Labelled paws (122lo)

Labelled paws anchor the gait where they are seen.

* **Names:** `paw_LF`, `paw_RF`, `paw_LH`, `paw_RH`, or `forepaw_left` / `left_forepaw` /
  `hindpaw_R` and the like, any case. Label the pad's centre when the paw is visible, and leave it
  unlabelled (or at low likelihood) when it is hidden.
* **Seen:** a paw counts as seen where its 2-D likelihood is at least 0.9. 3-D inference puts
  every frame of it somewhere, and an unplaced label on the floor along its camera ray, so the
  likelihood decides.
* **Planted:** a seen paw is planted where it moves slower than 40 mm/s and is no higher than
  12 mm, both scaled by the animal's size. With one camera the paws sit on the floor along their
  rays, so speed alone decides. Stances and swings shorter than 3 frames are merged into their
  neighbours.
* **Where it is seen, it is used as seen:** its stances are the seen ones, planted at their mean
  seen place, and it is lifted where it is seen moving. The rules (reach, the stride clock,
  balance) still decide the paws that are not seen, and when a seen paw is lost the rules take it
  over.
* **In the gait file:** a column `<paw>_observed`; in the summary, `<paw>_seen` (the share of
  frames).
* **Stage 4** (`dynamics --optimise`) keeps a seen, planted paw within 3 mm (σ) of where it was
  seen, instead of placing it freely.

On a synthetic walk (`tests/smoke_122lo_paw_anchors.py`):

* stance or swing agrees with the truth in every frame away from the frame either side of a
  lift-off or touch-down, against 68 % inferred;
* the planted hindpaws sit where they were planted, against 26 mm off inferred;
* stage 4 keeps them within 0.4 mm.

**The physics model** is DeepMind's virtual rodent:
* Each segment's mass comes from its collision shapes (density × volume):
  338 g in all, heaviest at the pelvis and abdomen. Each segment's centre
  of mass is tied to its nearest markers on the standing model, so the
  whole-body centre of mass follows the markers when the animal crouches,
  rears, turns its head or swings its tail. Over sampled spine postures it
  is within about 3 mm of the model's own.
* The hip and shoulder joints (the limb girdles) are tied to the markers
  in the same way.
* Each leg's reach, from girdle to paw over the joint ranges, is 86 mm
  for the hindlimbs and 65 mm for the forelimbs, at the model's size.

**The body in three sections** (patch 122lf): lower, mid and upper.

| section | segments | mass (model) | heading from |
|---|---|---|---|
| lower | pelvis, hind legs, tail | 212 g | `back_V2` → `back_L2` |
| mid | thorax, lumbar spine | 74 g | `back_L2` → `back_T4` |
| upper | shoulders, forelegs, neck, head | 52 g | `back_T8` → `head_back` |

* Each section has its own centre of mass, and its velocity and momentum
  split along its heading (forward), across it (sideways, + to the
  animal's left) and up.
* A heading is taken only where that stretch of the back is level enough
  to give one from above (within 60° of level). When the animal rears, the
  heading is held from the frames on either side.
* The hips move with the lower section and half the trunk. The shoulders
  move with the thorax: the head and neck swing on their own while the
  animal sniffs. Taking them in, or using one momentum for the whole body,
  put the forepaws' left–right phase further from the CatWalk's 0.5.
* Stance, swing and stride follow each girdle's **forward** speed, and the
  stride clock the body's. Sideways drift, swaying and turning on the spot
  no longer count as walking speed.

New columns in `<video>_gait.parquet`, all in mm/s, mN·s (kg × mm/s), °
and °/s:

* the body: `v_fwd_mm_s`, `v_lat_mm_s`, `yaw_rate_deg_s`, and the flags
  `heading_ok`, `turning` (over 90°/s) and `sidestep` (sideways speed over
  half the forward speed);
* per section: `<s>_com_x/y/z`, `<s>_heading_deg`, `<s>_yaw_rate_deg_s`,
  `<s>_v_fwd_mm_s`, `<s>_v_lat_mm_s`, `<s>_v_z_mm_s` and
  `<s>_p_fwd_mNs`, `<s>_p_lat_mNs`, `<s>_p_z_mNs`.

Steps get `v_fwd_mm_s` and `straight`. The walking strides in the summary
(stride, stance, duty factor, phases) are straight ones only: level, not
turning, not stepping sideways.

**Paw placement.** Paws are placed as rarely as the body allows, in the
order and at the times rats use (patch 122kx):
* A stride clock turns once per stride, at speed ÷ stride length, and
  stands still when the body does. Each paw's stance takes the first
  *duty factor* of its turn. The paws are offset as uninjured rats walk:
  hind left 0, hind right ½, fore left 0.39, fore right 0.89 (a lateral
  sequence: each forepaw lands about 0.39 of a stride after its hindpaw).
* A planted paw lifts when its turn's stance is over, once the paw on the
  other side has been down for (duty − ½) of a stride. It then swings
  until its next turn comes round (0.08–0.24 s), so a late paw catches up.
* **Scanning forward**, it lands where its girdle's place will be at
  mid-stance, half a stance later, read from the body's actual path rather
  than extrapolated from its speed. The place is beside the midline
  between the girdle pair, half the base of support out across that
  girdle's heading. A still body's paws land under the girdles.
* **Scanning backward**, once every stance's start and end are known, each
  paw is moved to where it stays closest to its place over the whole
  stance (the mean of its places), within its leg's reach at every frame.
  If no such point exists, the forward pass's place stays.
* Steps off the clock: a paw also lifts once its leg cannot reach it, or
  once it has fallen half a stance (at least a quarter of a stride) behind
  its place along its girdle's heading. Such a step must keep the body balanced (Hof 2008): the
  extrapolated centre of mass (position + velocity / √(g/h), which takes
  in momentum) must lie over the other planted paws and the place the paw
  will land, as it will be when it lands.
* No paw lifts before a minimum stance.
* A girdle too high for its leg to reach the floor (forelimbs when
  rearing) keeps that paw in the air.

On K7 (108 000 frames, mostly slow exploration), measured in each girdle
pair's own frame at mid-stance:

| | before (122kx) | 122lf |
|---|---|---|
| steps | 3138 | 3024 |
| fore–aft offset from the girdle, spread (MAD) | 7.7 mm | 3.9 mm |
| sideways offset from its place, 90th percentile | 28.4 mm | 12.8 mm |
| paw past the midline | 21 % | 8.5 % |
| hind → fore phase (CatWalk 0.39) | 0.33 | 0.39 |
| fore left → right phase (CatWalk 0.5) | 0.32 | 0.40 |
| ZMP outside the support | 72 % | 46 % |
| time | 264 s | 116 s |

What is left past the midline is mostly long, slow stances (1.1 s median)
in which the body pivots over a planted paw. A lift whenever a paw drifted
across was tried: it added 1300 short stances and left almost as many
paws past the midline (221 against 259), so it was dropped.

**Weight distribution.** The vertical load m(g + a_z) is shared among the
planted paws:
* Their centre of pressure sits at the zero-moment point,
  ZMP = CoM − h·a/(g + a_z), which accounts for acceleration.
* The sharing is as even as that allows, with no negative loads.
* If the ZMP falls outside the support (e.g. a rat rearing against a wall,
  whose forepaws rest on the wall, which the model does not know about),
  the stability margin is negative.

**The hips** (patch 122lh) sit the model's hip width apart (23 mm at its
size), either side of the hip labels' midpoint. K7's hip labels are 55 mm
apart (43–73 mm), on the skin over the thighs, and the hips taken from
them were as wide. Paw placement is measured from the midline between
each pair and does not change; each leg's reach does.

**Bounds** come from 108 uninjured young adult female rats crossing a
CatWalk: the pre-injury runs of Neckel et al. (2013), 5780 strides at
13–71 cm/s. They depend on speed v (mm/s, held at 100–710):

| Bound | Value | Seen (5–95 %) |
|---|---|---|
| Stance, forelimbs | 13.9 · v^−0.723 s (0.41 s at 13 cm/s, 0.20 s at 35, 0.12 s at 70) | 0.12–0.35 s |
| Stance, hindlimbs | 26.3 · v^−0.830 s | 0.12–0.36 s |
| Swing | 0.366 · v^−0.164 s (fore), 0.151 · v^−0.019 s (hind): 0.13–0.16 s | 0.10–0.20 s |
| Duty factor | stance ÷ (stance + swing): 0.7–0.75 at 13 cm/s, 0.6 at 35, 0.5 at 60 | 0.45–0.75 |
| Stride | 65 mm + 0.156 s × v, ≤ 187 mm | 82–163 mm |
| Interlimb phase | left–right ½; LH→LF 0.39; LH→RF 0.85 | 0.47–0.54; 0.33–0.45 |
| Base of support | 23 mm fore, 29 mm hind | 12–34, 18–38 mm |
| Shortest stance | 0.10 s | 2nd percentile |

TactileArena's demo recording (Lu et al. 2026; one rat, 58 stances,
13–25 cm/s) agrees within the CatWalk's scatter: strides within 10 mm and
duty factors within 0.05 of the CatWalk laws at the same speed. Its fixed
bounds remain available (*Bounds: TactileArena*; `--bounds tactilearena`).
Mouse values (Mendes et al. 2015) are kept for reference.

**Where the paws land against the girdles** (patch 122mm): at mid-stance a paw
sits beside the midline between its girdle pair, half the base of support out,
and `neutral_ahead_fore_mm` / `neutral_ahead_hind_mm` along the heading (0 by
default: under the girdles' midpoint).

**Bounds from a file** (patch 122mm): `mufasa-pose3d gait … --bounds-file B.json`
puts a JSON file's bounds over `--bounds` (its keys must be the bounds above;
lists become tuples; a `"bounds"` object inside is used if there is one;
`mufasa.pose3d.gait.load_bounds`).

**Calibrated on footfalls** (patch 122mn): `scripts/tactile_gait_calibration.py`
measures these rules on TactileArena's runway, where pressure plates record every
footfall. For each session it makes a camera from the plates' corners (TactileArena's
homography, through `tactile_paws.py`), infers the 3-D pose, runs the gait model,
and compares each confident footfall with it: where it lands against the girdles,
stance and swing against speed, strides, the interlimb phases. It fits them on part
of each rat's sessions and scores the model, default and fitted, on the rest. It
writes `tactile_gait_bounds.json` (for `--bounds-file`), a report, and a QC figure
per session. See the script's help for its inputs.

**The walking timing, only where the rat walks** (patch 122mu): the laws and the
interlimb phases come from walking rats. With `clock_min_speed_mm_s` above 0, a limb
pair slower than that is off the stride clock: a paw is moved once its neutral place
is `relax_shift_mm` (25) from it, one of a pair at a time, in balance. 0 (the default)
keeps the clock at every speed; the calibration sets it to the speed its laws were
fitted from (100 mm/s). Its scores also say how often the paw would be down by chance
(the model's steps shifted ½–1½ s): the model knows the rat's stepping only as far
as it beats that.

**Timed by the body's sway** (patch 122mv; `mufasa.pose3d.stride_clock`, `mufasa-pose3d gait
--stride-clock stride_clock.json`). The model's own stride clock counts the distance walked from an
arbitrary start, so it cannot know which foot is down. A stride clock fitted on measured
touch-downs reads that from the sway of the back, hips, head and tail: a ridge regression on
± ¾ stride round each frame gives the phase of the hind and of the fore pair (0 the left paw lands,
½ the right), followed forwards and backwards through the recording. While the rat walks, a paw is
lifted and landed by it; reach still forces a lift. The gait file gains `stride_phase_hind`,
`stride_phase_fore` and, 0 to 1, how sure each is (`…_sure`). It needs the 15 back, hip, head and
tail markers it was fitted on. The calibration fits it on the training sessions and scores it as
"sway".

On 24 held-out TactileArena sessions, for the 987 walking footfalls: the paw down when the plates
say so 72 % → 84 % (by chance 71 %), the nearest planted paw the right one 56 % → 79 %, within 20 mm
32 % → 57 %. Slow and standing footfalls hardly change: there the clock is not used.

The bounds are adult-rat values. For a juvenile, a mouse or an unusually
large rat, `--gait-scale k` scales lengths by k and times by √k (dynamic
similarity). `scripts/calibrate_gait_catwalk.py` re-fits the laws from the
Mendeley file (`Neckel_CatWalk_RRMPS.mat`, or its split parts) and writes
`mufasa/assets/gait/catwalk_rat_reference.json`: the laws, medians by
speed, percentiles and phases.

On synthetic walks at 60 fps, the estimated gait reproduces the laws:
strides within 8 mm and phases within 0.03 at 15, 30 and 50 cm/s. At
30 fps, walking faster than about 45 cm/s is near the frame rate's
limit: a 0.15 s stance is 4–5 frames.

**Size and mass.** Given a weighed mass (`--mass-g`) and no size, the size
is the cube root of the mass over the model's (patch 122mm; the summary's
`size_from` says which). Otherwise the animal's size against the model comes from the
straight distance from the nose to the tail's base, with the head low.
(Patch 122kw used the path along the back. A dataset's back labels need
not sit where the model's do, and noise lengthens a path through them;
on K7 that gave 1.4× the model, 916 g. Nose to tail base gives 1.2×.)
Size sets the body's geometry: the girdles, the legs' reach and the mass. Its mass is the model's × size³ unless you
give the weighed mass, which gives forces in grams-force. Size³ is only a
guess: weigh the animal.

**Output** in `derived/gait/<run>/`:
* `<video>_gait.parquet`, one row per frame: each paw's position,
  contact (1 down, 0 swinging, −1 its leg cannot reach the floor), load
  share and force; the centre of mass, its speed, the ZMP, the
  extrapolated centre of mass, the ZMP's margin inside the support, and
  the girdles. The summary is in the file's metadata.
* `<video>_steps.csv`, one row per stance: paw, touch-down and lift-off,
  position, stance and swing time, stride and duty factor.

The summary gives the median speed, the share of frames on 0–4 paws, each
paw's mean load share, strides, stance times and duty factors, and the
phases (LF→RF, LH→RH, LH→LF, LH→RF). In the 3-D viewer, *View & models →
Load… → `<video>_gait.parquet`* draws the planted paws (sized by load),
the support polygon, the centre of mass over the floor and the ZMP (green
inside, red outside). With the virtual rodent loaded too, its legs follow
the gait (patch 122lh; see *The legs* below).

**Limits.**
* A single camera's heights are uncertain, and the centre of mass and the
  girdles inherit that.
* The model knows only the floor: walls and climbing are unsupported.
* Footfalls are inferred, not seen. Check them against a pressure floor or
  labelled paws where you can (TactileArena's data has both).
* The timing follows rats walking straight along a runway at 13–71 cm/s.
  Slower than that the duty factor is held at its slowest value and the
  stride grows longer in time. Under about 2 cm/s (a stride longer than
  4 s) the clock stops, and turning on the spot or shifting the weight is
  stepped off the clock, by reach and balance alone.

## Camera animation

Tick **Animation** in the 3-D viewer to open the editor (patch 122kp).

1. Go to a frame and set up a view (orbit, zoom, pan, or *Camera*), then
   press **Add key**. Repeat for each key. The key is inserted after the
   selected one. The move from the previous key gets a real-time length:
   the difference in frames. If two keys are on the same frame, the move
   gets 2 s, and the data freezes while the camera moves.
2. In the table, set each key's *Video frame*, its *To next* length (in
   output frames, with seconds shown) and its *Easing*:
   * *Ease in-out* starts and stops gently at each key;
   * *Linear* moves at a constant rate;
   * *Spline* is a smooth curve through the keys that does not stop at
     them.
   **Update key** sets the selected key to the current view.
   Double-clicking a row or pressing **Go to** shows that key.
3. Drag the timeline or press **Preview** to play the move in the viewer.
4. Press **Render video…**. You can set the size, the fps, *Video below*
   (the video under the 3-D view) and *Frame label*. The 3-D view's own
   settings are used: box, shadows, height lines, trail, video in 3-D and
   its opacity. The output is .mp4 (mp4v) or .avi (MJPG). The camera path
   is saved beside it as `.camera.json`. **Save…**/**Load…** keep paths
   for later.

The data frame moves linearly between keys, so a length longer than the
frame difference plays in slow motion. The azimuth turns the short way
round, and the zoom changes at an even rate. A move between two *Camera*
keys stays in the recording camera's view and only zooms and pans. A move
into or out of it blends the two projections, so there is no jump. Render
a saved path without the GUI (e.g. on the server):

```
mufasa-pose3d render-animation K7.camera.json --pose K7_3d.parquet --video K7.mp4 --out K7_anim.mp4 [--size 1920 1080] [--fps 30]
```

## Motion capture (C3D)

*Import motion capture (C3D)* (tab) / `mufasa-pose3d import-c3d` reads
`.c3d` files from motion-capture systems (Vicon, Qualisys, OptiTrack,
Cortex, …) into `sources/pose3d/<trial>_3d.parquet`: millimetres, z up,
one row per mocap frame, `_likelihood` 1 where the marker was measured and
0 where it was missing, the residual in `_residual_mm`. They open in the 3-D
viewer (choose *(no video)*, or a video with the same name) like 3-D
inference runs — e.g. as ground truth for the single-camera estimate.

* *Up axis in the file*: most systems use z up; OptiTrack and some Vicon
  setups y up — that axis becomes z.
* *Rename markers* `HeadF=head_nose, SpineM=back_T8`: project names give the
  rat skeleton in the viewer; otherwise give *Skeleton* lines `a-b, b-c`.
* *Floor height in the file* (`--floor-z`): where the lab's floor is, after
  turning to z up. It is moved to z = 0, which gait needs. The import says
  so when markers lie below the floor (patch 122kz).
* The reader needs nothing beyond NumPy: integer and floating-point files,
  Intel, DEC and big-endian (MIPS/SGI) processors, labels beyond 255
  (`LABELS2`…), units in m / cm / mm, more than 65 535 frames. Analog
  channels (force plates, EMG) are not imported.

```
mufasa-pose3d import-c3d trial01.c3d trial02.c3d --project project.toml [--up y] [--rename HeadF=head_nose] [--edges a-b,b-c]
```

## Output

`derived/pose3d/<run_id>/<video>_3d.parquet`: `frame`, per marker
`_x/_y/_z` (mm), `_likelihood`, `_reproj_px`; single-camera runs add
`pelvis_pitch_deg`, `lumbar_angle_deg` and `spine_length_mm`. Metadata
(`mufasa_pose3d`): camera (3×4 `P`), box, skeleton edges, method, a
per-video report. `run.toml` and `report.json` sit beside them.

## The 3-D pose file

Patch 122kz writes down the contract every 3-D stage relies on
(`mufasa/pose3d/io.py`):

| Column or key | Meaning |
|---|---|
| `<marker>_x`, `_y`, `_z` | millimetres; z up; **the floor at z = 0** |
| `frame` | the video frame of each row, in order, each once |
| `<marker>_likelihood`, `<marker>_reproj_px` | optional, per marker |
| other columns (`lumbar_angle_deg`…) | optional, per frame |
| metadata `mufasa_pose3d` | `units`, `fps`, `method`, `camera`, `edges`, `box_x/_y/_z`, `report` |

Every reader finds markers with one rule (`pose_markers`): a name with `_x`,
`_y` and `_z` columns. A name `<m>_var` is skipped when `<m>` is a marker. These
are the per-axis variances the Kalman v2 smoother writes into 2-D pose files.
Single-camera runs made from a smoothed 2-D file once reconstructed them as
markers of their own (K7: 15 such, up to 2,000 km away, which set the 3-D
viewer's volume). Such files now read as their real markers without being
rebuilt.

`check_pose3d` lists what a file breaks: no frame rate, frames out of order
or missing, markers below the floor, units other than mm, derived columns.
Gait reports it with its results, and says when it assumed 30 fps.

## 3-D features

*Compute Features* has a **3-D features** group (patch 122ko). Each family
reads the video's 3-D pose file: by default from the newest
`derived/pose3d/<run>` that has the video, then `sources/pose3d/` (motion
capture). You can also pick one run, or motion capture, under *3-D pose
from*. The output goes to `derived/features/<family>/<video>.parquet`, like
the 2-D families, with one row per video frame:

| Family | Columns |
|---|---|
| 3-D BODY-PART HEIGHTS (MM) | `Height (mm) <marker>`: height above the floor |
| 3-D TWO-POINT BODY-PART DISTANCES (MM) | `3-D distance (mm) a-b` for every marker pair |
| 3-D FRAME-BY-FRAME BODY-PART MOVEMENTS (MM) | `3-D movement <marker> (mm)`: distance moved since the previous frame |
| 3-D BODY POSTURE ANGLES (DEGREES) | head pitch, head roll (right side up is positive), body pitch (`tail_V6` → `head_back`), head pitch relative to the body, `Spine bend at <joint>`, pelvis pitch, lumbar angle |

`Spine bend at <joint>` is the change in elevation, in the body's heading
plane, from the segment behind the joint to the segment in front of it. It
is positive when the back is concave (bending up toward the head) and
negative when it is hunched. An angle is left out when its markers are
missing.

Frames that are missing from the 3-D file are written as NaN for heights
and angles, and as -1 for distances and movements (the 2-D convention).
Videos without a 3-D file get no 3-D features, and this is reported. If
you ask only for 3-D families and no video has a 3-D file, the run stops
with an error.

## Command line

The pipeline's steps under their pipeline names. [`docs/cli.md`](cli.md#mufasa-run) walks through
them with worked examples (one step at a time, all of it, one animal over several sessions, a
loop over every session), alongside `mufasa list`, `info`, `project` and `doctor`.

```
mufasa run --list
mufasa run calibrate box marks.json --width 300 --camera-height 500 --out camera_K7.toml
mufasa run 3d-inference --pose K7.parquet --camera camera_K7.toml --out K7_3d.parquet
mufasa run gait-extrapolation K7_3d_heights.parquet --out K7_gait.parquet
mufasa run all --pose K7.parquet --camera camera_K7.toml [--out-dir D] [--muscles rat.osim] [--optimise]
               [--from heights] [--to gait-extrapolation] [--force] [--dry-run]
```

* Each `mufasa run <step>` takes the `mufasa-pose3d` command's options
  (`mufasa run <step> --help`).
* `mufasa run all` chains 3d-inference → heights → gait-extrapolation → dynamics for one video.
  The files are `<stem>_3d.parquet`, `<stem>_3d_heights.parquet`, `<stem>_gait.parquet`
  (with `<stem>_steps.csv`) and `<stem>_dynamics.parquet`, in one folder.
* A step whose output is newer than its inputs is skipped. Every step run is appended to
  `<stem>_run.json`: the command, mufasa's version, the time taken, the exit code.
* `--pose3d X_3d.parquet` starts from a 3-D pose file instead of the 2-D labels. Each step's
  extra options go in `--infer-args`, `--gait-args` and `--dynamics-args`, quoted.

```
mufasa-pose3d calibrate-box marks.json --width 300 --camera-height 500 --out sources/calibration/camera_K7.toml
mufasa-pose3d calibrate-checkerboard board.mp4 --pattern 9 6 --square-mm 20 --out lens.toml
mufasa-pose3d calibrate-box marks.json --length 554 --width 300 --intrinsics lens.toml --out camera_K7.toml
mufasa-pose3d infer --project project.toml [--video STEM ...] [--no-kalman] [--stereo camA camB] [--workers N] [--device cuda]
mufasa-pose3d gpu-check
mufasa-pose3d infer --pose labels.parquet --fallback kv2.parquet --camera camera_K7.toml --out K7_3d.parquet
mufasa-pose3d smooth K7_3d.parquet --camera camera_K7.toml --out K7_3d_smooth.parquet
mufasa-pose3d heights K7_3d.parquet --out K7_3d_h.parquet
```

## Solver: GPU, PyTorch or SciPy

The head and spine-chain fits (most of the time) run on

* **GPU** — PyTorch with CUDA; several videos share the GPU (up to 4 at
  once, in fresh processes);
* **CPU (PyTorch)** — the same code on the CPU, about 2× faster than SciPy
  per core;
* **CPU (SciPy)** — the original.

The two PyTorch solvers need PyTorch 2.7 or later in Mufasa's environment
(`pip install "mufasa[pose3d]"`, or `".[qt,pose3d]"` from a checkout).
Without it only SciPy is offered, and the greyed-out choices say why. On
Linux, PyTorch 2.11+ from PyPI is a CUDA 13 build, which needs a driver
whose `nvidia-smi` shows CUDA 13. With an older driver, first install
`pip install torch --index-url https://download.pytorch.org/whl/cu128`.
RTX 50xx (Blackwell) cards need 2.7+ built for CUDA 12.8 or later.
`mufasa-pose3d gpu-check` names what is missing: PyTorch, a CUDA build,
a hidden GPU (`CUDA_VISIBLE_DEVICES`), the driver, or kernels for the card.

*Solver* (tab) / `--device auto|cuda|torch-cpu|cpu` (CLI) /
`MonoConfig.device`; *auto* (default) takes the first available. The
PyTorch solver is a port of SciPy's trust-region solver (same steps, exact
derivatives), so results match within rounding (K7, 13 000 frames: median
difference 2·10⁻⁵ mm, 99th percentile 4–5 mm in poorly constrained
frames). PyTorch comes with the `gpu` extra (`pip install -e '.[gpu]'`);
an RTX 50xx (Blackwell) needs a CUDA ≥ 12.8 build. Check a machine with

```
mufasa-pose3d gpu-check
```

(a synthetic run on CPU and GPU: time and agreement).

## Workers

*Workers* (tab) / `--workers` (CLI; default: all cores but one) /
`RunSettings.workers`: several videos run at once, one process each; a
single video splits its 6000-frame head and spine chunks over the
workers instead. Each worker needs about 1.5 GB for a 30-minute video.

Each worker runs NumPy, SciPy and PyTorch with **one thread** (patch 122lc).
Before 122lc each worker's libraries started a thread per core. 8 workers on
a 16-thread machine reached a load average of 118, with the CPU busy but
spinning: 10 videos took 14 hours instead of minutes. Launching Mufasa with
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` works around it
on older versions. A worker that dies (out of memory, stopped from outside)
ends the run with an error that says how many videos are done and where.

## Model data

`mufasa/assets/models/pose3d/rat7m_trunk_prior.npz` — 80 000 frames of
Rat7M motion capture (Dunn et al. 2021, *Nature Methods*; CC BY 4.0),
rebuilt by `scripts/build_rat7m_prior.py <mocap dir>`. It runs on the CPU in seconds (7 files,
1.06 million frames: 4 s). Its options:

* `--per-rat`: an equal share of the rows from each rat;
* `--pattern` / `--subject-regex`: other file names (default `mocap-s*-d*.mat`, the rat from
  `-s<n>-`), searched in subfolders too;
* `--workers N`: reads the files in parallel;
* `--rows N`.
`mufasa/assets/models/pose3d/virtual_rodent/` — DeepMind's virtual rodent
(dm_control `rodent.xml` and skin, Apache 2.0) and the limits worked out
from it (`scripts/build_virtual_rodent_limits.py`). See
`mufasa/assets/models/pose3d/README.md`.

## Limits

* One camera cannot see roll or depth directly; heights between the head
  and the floor come from Rat7M posture statistics, not from the image.
* When a rat rears, its back is nearly vertical and spine labels stack
  above each other from overhead; a few pixels of label noise can still
  bend the back backwards in some frames.
* The camera height must be measured (or solved with a checkerboard).

**Correcting the paws on the runway video** (patch 122mw): `scripts/tactile_runway_labels.py` takes the body's, the
testes' and the paws' markers through the runway video's own warp, so all 20 lie on it beside the pressure, and
proposes the frames with the most doubtful paws in a FreeDLC project. `estimate_testes.py --project` and
`body_model_refine.py --project` read labels made on runway videos, and write their proposals for them, through the
same warp (the video's `.runway.toml`). With a camera video and a runway video of one session in a project, the one
with labels is used, the runway video if both or neither have them.

**Where the weight is** (patch 122mx): on TactileArena's plates the centre of pressure lies ahead of the model's centre
of mass: about 8 % of the hips-to-shoulders distance at rest, 27 % in a walking rat, none when it is up. `load_ahead_still`
and `load_ahead_walk` (0 by default; `tactile_gait_calibration.py` fits them) move the load that far forward, growing
with speed up to `load_walk_mm_s` and fading as the shoulders rise. They change the loads, forces and `zmp_*` columns
only, not the steps. The plates miss some lightly set paws of a resting rat, mostly fore, so the loads at rest are the
least certain.

**Rearing** (patch 122mx): the gait file has `shoulder_height_mm` and `rearing`, and `<video>_rears.csv` a row per rear:
start, end, duration, peak height and when, where the hips were, how far they moved. A rear is the shoulders above
`rear_height_mm` (80), until they are below `rear_down_mm` (65); ups and downs under `rear_min_s` (0.3 s) are not counted.
The heights scale with `--gait-scale`.
