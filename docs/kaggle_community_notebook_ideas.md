# Techniques from two public Biohub notebooks, and what they mean for us

Read alongside `CLAUDE.md`. This documents what two public Kaggle notebooks do
*differently* from our pipeline, why each choice works mechanically, and which of our
own files each one bears on. Nothing here is a recommendation to adopt wholesale — the
last section ranks them.

Sources reviewed 2026-08-30:

| notebook | public LB | shape of the approach |
|---|---|---|
| xiaoleilian, *Biohub Cell Tracking — 3D U-Net (Training)* | **0.841** | one plain 3D U-Net detector, no learned linker |
| dalloliogm, *Biohub Exp196 DeepCenter Gap Confirmed* | **0.915** | detect → score links → ILP select → repair, built on public detector artifacts |
| ours, `baseline_v1_classical.ipynb` | 0.834 | classical DoG detector + Hungarian |

The 0.841 number is the interesting one. It is a *single per-frame U-Net with no learned
linker at all*, and it beats our whole v1 pipeline. Most of what follows is about why.

---

## 1 · The detection loss: sparse GT is label noise, not class imbalance

**This is the important section.** It explains the training collapse we hit, and it is
the one change already applied to `notebooks/baseline_v3_unet_ilp.ipynb` §14.

### What we were doing

Our old `voxel_targets()` marked exactly one voxel positive per annotated cell and left
every other voxel in the volume as a target-0 negative, weighted
`det_neg_weight / n_neg`. A focal factor `(1 - p_t) ** gamma` then concentrated gradient
on whichever voxels were currently hardest.

### Why that collapses

Ground truth here is **~0.2% dense** — roughly one annotated cell per frame against
~258 real ones. So on every step, that loss took thousands of voxels sitting on *real,
correctly-detected nuclei* and told the network they were background.

This is worth naming precisely, because the name determines the fix. It is **not class
imbalance** (too few positives relative to negatives). It is **false-negative label
noise**: a large fraction of the voxels labelled negative are *actually positive*, and
the labelling process — human annotators covering 0.2% of cells — guarantees it.

The distinction matters because the standard tools for class imbalance do not help here
and can make things worse:

- *Reweighting positives up* (`1/n_pos` vs `det_neg_weight/n_neg`, which we already did)
  balances the two terms' total mass but does nothing about the negatives being wrong.
- *Focal loss* actively **amplifies** the problem. Its whole purpose is to concentrate
  gradient on examples the model currently disagrees with. A real, unannotated nucleus
  that the detector correctly fires on is *exactly* such an example — high predicted
  probability, label 0 — so `(1 - p_t) ** gamma` hands it the **largest** weight in the
  batch. Focal loss finds the mislabelled cells and pushes hardest on them.

The result is a self-reinforcing collapse, which is precisely what our 30-epoch run
showed before it was stopped at epoch 20:

```
epoch  0   train 0.0817   val 0.0470   recall 0.730   peaks/frame 212
epoch  5   train 0.0713   val 0.0735   recall 0.355   peaks/frame 140
epoch 10   train 0.0946   val 0.1306   recall 0.114   peaks/frame  85
epoch 20   train 0.1106   val 0.1358   recall 0.133   peaks/frame  92
```

Note the signature: **train loss rising** (0.082 → 0.111) while recall and peak count
fall together. A model that was merely overfitting would drive train loss *down*. Rising
train loss with falling output means the optimiser is walking into a minimum that the
loss genuinely prefers and we do not — "predict nothing" scores well when most positives
are labelled negative. And because `detect_and_match()` trains the linker on the
detector's *own* peaks, fewer peaks meant less positive signal next epoch, which meant
fewer peaks still.

`CLAUDE.md` recorded this as the detector being "deliberately miscalibrated", compensated
at inference by `det_threshold=0.99`. That is a workaround for the symptom. The 0.841
notebook fixes the cause.

### The fix: a three-tier weight with an explicit ignore class

The correct treatment for false-negative label noise is to **stop supervising the voxels
you cannot label**. Split what used to be one undifferentiated "negative" class in two,
using image intensity as the proxy for "could this plausibly be a cell":

| tier | condition | weight | reasoning |
|---|---|---|---|
| positive | `target > det_pos_threshold` | `1 / n_pos` | annotated GT centre — trustworthy label |
| background | `img <= quantile(img, det_bg_quantile)` | `det_neg_weight / n_neg` | confidently dark, so a *trustworthy* negative |
| ignored | everything else | `det_neg_weight * det_ignore_weight / n_neg` | bright but unlabelled — probably a real cell, so barely supervised |

The ignored tier is the whole idea. A bright voxel with no annotation is far more likely
to be an unlabelled nucleus than background, so we decline to train on it rather than
train on it wrongly. It keeps a small non-zero weight (0.05) rather than exactly zero,
which keeps a weak prior against the heatmap saturating everywhere.

This is the same family as *positive-unlabelled learning*: labelled positives, and a
large unlabelled pool that must not be treated as negative. The intensity quantile is
what lets us carve a trustworthy negative set out of that pool for free — no extra model
required, because "very dark" is a reliable indicator of "not a nucleus" even though
"bright" is an unreliable indicator of "is a nucleus".

### Gaussian-stamped targets

The same notebook stamps a small Gaussian at each GT centre rather than a single voxel,
**max-composited** so two nearby cells never sum past 1.0.

Two independent reasons this matters, beyond the loss weighting:

1. **Localisation becomes learnable.** With one positive voxel in ~10⁶, being one voxel
   off is penalised exactly as hard as being fifty off — the loss surface carries no
   gradient toward the right answer, only a delta function at it.
2. **It defines the positive tier.** `det_pos_threshold` cuts the soft blob, and the
   shoulder of the Gaussian (below the threshold, above background) lands naturally in
   the *ignored* tier — a soft transition zone around each cell rather than a hard
   positive/negative boundary one voxel wide.

Max-compositing rather than summing matters because BCE requires targets in `[0, 1]`;
two overlapping blobs that summed would produce an out-of-range target.

### What changed in our code

`baseline_v3_unet_ilp.ipynb` §14 now implements both. New `Config` knobs, all classified
into `TRAIN_FIELDS`:

```
det_gauss_sigma_vox = 1.0    # width of the stamped blob, voxels
det_pos_threshold   = 0.5    # blob value above which a voxel is positive
det_bg_quantile     = 0.5    # intensity quantile below which a voxel is a true negative
det_ignore_weight   = 0.05   # multiplies det_neg_weight on ignored voxels
```

Two implementation details that are easy to get wrong, both caught by the unit test
rather than by reading:

- **The two negative tiers must share one normaliser.** Normalising each tier by its own
  voxel count seems natural and is backwards: there are far fewer ignored voxels (474 in
  the test) than background ones (32273), so per-tier normalisation handed each *ignored*
  voxel a **larger** weight than each background voxel — 2.1e-6 against 6.1e-7, a 3.4×
  inversion of the intent. Dividing both by `n_bg + n_ign` keeps their per-voxel ratio at
  exactly `det_ignore_weight`.
- **Use `<=` for the background cut, not `<`.** A region at exactly the quantile value
  otherwise yields *zero* true negatives, leaving nothing at all pushing the heatmap down.

### Downstream consequence

`det_threshold = 0.99` was inherited from upstream *specifically because* the old loss
trained real cells as negatives. That premise no longer holds, so 0.99 is now too high on
principle and should be swept downwards, reading `total_node_ratio` to decide how far.

---

## 2 · Architecture: what the 0.841 notebook does *not* have

Their `UNet3D` is deliberately ordinary:

- Three encoder stages built from a repeated `Conv3d(3×3×3) → BatchNorm3d → ReLU` pair,
  widths `base, 2·base, 4·base` with `base = 24`, a `4·base → 8·base` bottleneck.
- `MaxPool3d(2)` down, `ConvTranspose3d(..., 2, stride=2)` up, standard skip connections.
- A `Conv3d(base, 1, 1)` head emitting centre-heatmap logits at input resolution.
- One frame in, one heatmap out. **No cross-frame temporal attention.** **No learned
  linker.**
- Trained 40 epochs over 171 movies, ~16 frames sampled per movie, batch 16.

Compare ours (`tracking_cellmot.models`): `TemporalUNet3D` carries per-voxel attention
*across time* in its encoder stages, and `SimpleNodeTransformer` does bidirectional
cross-attention over two frames' node features plus a chunked, gradient-checkpointed pair
MLP scoring every `(t, t+1)` pair.

**We are strictly more complex and currently score lower.** That is the finding worth
sitting with. It does not prove temporal attention is worthless — their detector was
trained on 171 movies with a loss that works, and ours was trained on a loss that
collapsed, so the comparison is confounded. But it does mean the burden of proof has
flipped: the architectural machinery should be *demonstrated* to buy score, by holding
the linker fixed and swapping detectors, rather than assumed.

### Their anisotropy handling is the opposite of ours

Voxels are `z = 1.625 µm`, `y = x = 0.40625 µm` — z is sampled 4× coarser, though the
physical field of view is a cube (see `CLAUDE.md`).

They **pool XY by 4×**, bringing the volume to roughly isotropic ~64³, then normalise
intensity between the 50th and 99.5th percentiles.

We downsample `(1, 2, 2)` by default — 2× in XY, keeping ~2× residual anisotropy — and
`img_proc.resample_image_to_isotropic` (which hard-requires CUDA) is the alternative.

Pooling XY *down* toward Z's resolution rather than interpolating Z *up* is the cheaper
and more honest direction: it discards real information, but it never invents any, and it
makes every isotropic-kernel operation downstream (`gaussian_filter`, `blob_dog`,
`peak_local_max`) correct by construction instead of requiring per-axis sigma correction
everywhere. The cost is XY localisation precision, which matters against a 7 µm matching
radius — 4× pooling gives 1.625 µm XY voxels, still comfortably inside it.

### Their validation split is leak-free by construction

Splits are grouped **by embryo**, and the 4 public-LB movies are never trained on. Since
train/test here are embryo-disjoint (`CLAUDE.md`), any split that puts two movies from
one embryo on opposite sides reports a validation number measuring something easier than
the leaderboard does. Worth auditing `select_eval_samples()` against — though with local
data being 26 samples of the single embryo `44b6`, we cannot construct an embryo-disjoint
local split at all, which is itself the reason local rankings do not transfer.

---

## 3 · Detector ensembling by logit averaging

The 0.915 notebook runs **two independently seeded** temporal detectors and averages
their aligned logit fields before doing anything else:

```
d_shared(x) = (1 − α) · d_A(x) + α · d_B(x),     α ≈ 1/2
Q = peaks( d_shared )
```

The mechanically important detail is **where** the average happens: on the **logits**,
*before* thresholding and peak extraction — not on the two models' final peak lists.

That ordering is the entire benefit. Detection error near threshold is dominated by
variance: a marginal nucleus sits close to the cut, and seed-level noise decides which
side. Averaging the continuous fields reduces that variance before the decision is made,
so marginal cells resolve consistently. Averaging *after* thresholding throws away the
confidence information and leaves you merging two discrete point sets — which forces an
arbitrary matching radius and can *create* duplicate detections where the two models
localised the same cell slightly differently.

Duplicates are specifically bad for us: `CLAUDE.md` records that recall is saturated at
0.95–0.98 and now **anti**-correlates with score (`corr = −0.797`), because extra
detections split cells and steal the bipartite node match. Logit-space averaging is the
variant that avoids manufacturing them.

Cost is 2× detector inference, which is ~90% of per-sample time. Cheap to prototype
(train the same config under two seeds), and it composes with everything downstream.

---

## 4 · A learned local-association ranker

Instead of scoring a candidate link by distance alone, they train a model over **22
features** per candidate edge and feed its output probability `p_ij` into the ILP.
Features visible in their preflight check include:

- `motion_dist_um` — displacement after motion projection, not raw displacement
- `motion_gain_um` — how much the motion model *improved* over the raw distance
- `edge_abs_z_um` — z-displacement separately, because z is 4× coarser and its errors are
  not exchangeable with xy errors
- `source_has_prev`, `target_has_next` — topological context: does this node already have
  a history, does the target have a future
- `target_best_next_prob` — **competition**: how good is the target's own best onward
  link. A target with a strong continuation elsewhere is a worse choice for this edge.
- `t_norm` — normalised timepoint, letting the model learn that motion statistics change
  over developmental time

The pattern worth extracting is that most of these are **relational, not geometric**.
`target_best_next_prob` in particular is information a per-pair distance cost cannot
express at all: it is about the *other* candidates competing for the same node. Our
Hungarian and ILP linkers get some of this implicitly through the global assignment
constraint, but the ranker gets it as an input feature, before the solver runs.

### Whether this is worth building for us — measure first

This is exactly what the new `conditional_linking_accuracy()` diagnostic
(`baseline_v2_motion_ilp.ipynb` §14) exists to answer, and **the first run says no.**

On 3 local samples, our current pipeline:

```
pooled conditional linking accuracy = 1.0000   (119/119)
FP attribution: 0 from mislinking two matched nodes,
                28 from linking a matched node to an undetected one
pooled linking ceiling             = 0.7396
```

Every single link drawn between two nodes that both matched ground truth is **correct**.
Zero mislinks. All 28 false positives trace to a node linked to a cell the detector never
found. A better edge-scoring model improves the number that is already 1.0.

That directly contradicts the standing conclusion in `CLAUDE.md` that the pipeline is
"linking-limited, not detection-limited". The v1 evidence for that claim was
`linking_ceiling() = 0.926` against `edge_jaccard = 0.766`, read as "0.16 recoverable by
linking alone". The conditional measurement says the gap is not mislinking — it is edges
whose endpoint does not exist.

**Caveat, stated plainly:** n = 119 evaluable edges across 3 samples of the single embryo
`44b6`. That is small, and it is the regime `CLAUDE.md` already warns about. Re-run on
the Kaggle train subset at `EVAL_N=25` before treating it as settled. But 119/119 with
zero errors is a strong enough signal to re-order priorities now.

---

## 5 · Asymmetric ILP costs

Their lineage objective, over binary edge variables `x_ij`, appearance `a_i`,
disappearance `b_i`, and division `v_i`:

```
min  − Σ p_ij · x_ij  +  0 · Σ a_i  +  1.5 · Σ b_i  +  1.0 · Σ v_i
```

The three constants are the design, and their **asymmetry** is the point:

- **Appearance costs 0.** A track may begin anywhere, free.
- **Disappearance costs 1.5**, the most expensive term. A track ending is heavily
  penalised.
- **Division costs 1.0.** A fork is allowed but must pay for itself.

Reading it as a prior: cells legitimately *enter* the field of view — drifting in,
becoming resolvable, appearing at `t=0` — so penalising births charges rent on normal
biology. But a cell rarely just *stops*: a track that ends mid-sequence is usually a
tracking failure, not a death. Making disappearance expensive and appearance free means
the solver, faced with a fragmented lineage, prefers connecting through to leaving a
dangling end. It is a global structural prior that no per-edge cost can express, because
it is about what happens at track *boundaries*.

Contrast ours (`baseline_v3_unet_ilp.ipynb`):

```
ilp_appearance_weight    = 0.1
ilp_disappearance_weight = 0.1      # symmetric with appearance
ilp_division_weight      = 1.0
```

We charge appearance and disappearance **identically**, and both an order of magnitude
below their disappearance cost. So our solver is close to indifferent about fragmenting a
track, where theirs strongly resists it.

This is a two-line change and among the cheapest things on this list to test.

Note also how it interacts with something we already measured. `CLAUDE.md` records that
short-track pruning *hurt* (`min_track_len` costs 0.014, "removes real fragments, not just
noise"). Asymmetric costs attack the same problem from the other end: instead of deleting
fragments after the fact, make the solver not produce them. That is the better place to
fix it — pruning discards information, the cost prior uses it.

---

## 6 · Conservative, density-adaptive gap repair

Their repair is deliberately narrow. A gap is considered **only** between a track's
terminal node and a later track's start, **only one frame wide**, and the bridged
position is the plain linear midpoint:

```
q̃(t+1) = ( q(t) + q(t+2) ) / 2
```

The interesting part is the gate. Rather than a fixed micrometre threshold, the tolerance
adapts to **local cell density**, measured as the median nearest-neighbour spacing around
each of the two gap endpoints:

```
s_ij = ( s_i + s_j ) / 2
δ_ij = clip( 0.04 · (s_ij − 6.5),  −0.125,  +0.125 )
```

So the gate widens by up to 12.5% in sparse neighbourhoods and tightens by up to 12.5% in
dense ones, pivoting around a reference spacing of 6.5 µm, and the `clip` bounds how far
the adaptation can run.

Why this is the right shape: bridging a gap is a bet that no *other* cell could explain
the bridged position. In a sparse region that bet is safe over a longer distance — there
is nothing else nearby to confuse it with. In a densely packed region the same distance
might span two or three other nuclei, and the bridge is likely to be wrong. A fixed
threshold has to be tuned for the average density and is therefore too permissive in
dense regions and too conservative in sparse ones *simultaneously*.

That is a real concern for this dataset specifically: `CLAUDE.md` records true density
spanning **74–786 cells/frame across local samples, a 10.6× range**. A single fixed
`gap_max_um = 12.0` cannot be right across that span.

Ours is fixed-threshold throughout: `gap_max_um`, `gap_max_frames`, `gap_total_um`,
`gap_max_added_frac`. We do already allow multi-frame gaps (`gap_max_frames`), where they
allow only one — so ours is the more aggressive design with the less careful gate.

Worth noting our v2 result that gap repair **reversed sign** between versions: negative in
v1 (0.715 → 0.700), the single biggest win in v2 on top of two-pass linking. `CLAUDE.md`
explains why — better links mean the bridged track ends really are the same cell. A
density-adaptive gate is the natural next refinement of a step that is now helping.

They also use a second model (`DeepCenter`) purely to **confirm** marginal repairs — not
to propose them. Using an independent model as a veto on the uncertain cases, rather than
as another source of candidates, is a good pattern: it can only remove bad bridges, never
add new failure modes.

---

## 7 · Lineage invariants — confirmation, not a new idea

They validate the final graph against four structural conditions:

```
t_j = t_i + 1     for every edge (i, j)      — strictly forward, consecutive frames only
deg⁻(i) ≤ 1                                  — no merges
deg⁺(i) ≤ 2                                  — branching is binary cell division
E ⊆ V × V                                    — every edge references existing nodes
```

These are **exactly** the sanitisation rules our metric already applies before counting
(`CLAUDE.md`: duplicate edges deduped, non-consecutive edges dropped, merges collapsed,
out-degree capped at 2). So this is confirmation that we are not missing a repair stage —
not a technique to adopt.

The one thing it changes is *where* the check lives. Enforcing invariants before the
metric does means violations become a visible assertion failure in your own pipeline
rather than silent edge deletions inside the scorer, which is strictly better for
debugging. Cheap to add to `check_pipeline()`.

---

## 8 · Where this leaves us

The score decomposition the Kaggle forum comment recommended is now complete. What we
have, and what it says:

| axis | tool | current reading |
|---|---|---|
| detection recall @ 7 µm | `node_recall()` (`metrics.py`) | 0.836 mean (3-sample run) |
| detection ceiling | `linking_ceiling()` (v2 §14) | **0.7396** pooled |
| conditional linking accuracy | `conditional_linking_accuracy()` (v2 §14, **new**) | **1.0000** (119/119) |
| division availability | `division_geometry()` (v2 §14) | 6/6 parents + both daughters detected |
| division ranking | `fork_score_separation()` (v2 §14) | not yet run at scale |

**The headline: the linker is not the bottleneck. The detector is.**

Conditional linking accuracy is perfect and every false positive traces to a missed
detection. So the ranked priorities:

1. **Get the detector training.** Already done — §1's loss fix is applied to
   `baseline_v3_unet_ilp.ipynb`. Everything else is downstream of having a detector that
   does not collapse. Re-sweep `det_threshold` downwards afterwards; its 0.99 default was
   a workaround for the loss bug that no longer exists.
2. **Asymmetric ILP costs** (§5). Two-line change, attacks track fragmentation at the
   source rather than by pruning, which we measured as harmful.
3. **Density-adaptive gap gate** (§6). Refines a step that is now our biggest post-
   processing win, and the 10.6× density range across samples means a fixed gate is
   provably mis-sized on most videos.
4. **Logit-space detector ensembling** (§3). Reliable variance reduction, composes with
   everything, but costs 2× inference — and it is a detector improvement, so it only pays
   off after step 1.
5. **Learned association ranker** (§4). *Deprioritised.* It optimises a quantity currently
   measured at 1.0. Revisit only if `conditional_linking_accuracy()` at `EVAL_N=25` comes
   back well below 1.0 — the 3-sample local reading is too small to be final.

Two standing methodology notes, both from the forum comment and both already reflected in
how the notebooks are built:

- **Change one side at a time.** Detection is cached by `detection_key()` over
  `DETECTION_FIELDS`, and `check_pipeline()` asserts the detector is bit-identical across
  linker variants. Keep it that way — post-processing that changes the candidate set and
  the graph simultaneously will look like a linking win when it is a detection change.
- **Divisions are pooled globally** across videos and the term is worth only 0.1, so it
  rewards precision, not coverage. A handful of false forks per video erases it entirely
  (v1's heuristic scored 2 TP / 522 FP → 0.004). Any division work needs a hard per-video
  cap, which v2's two-pass scheme already has.

---

## Correction to `CLAUDE.md`

`CLAUDE.md` states the pipeline is *"linking-limited, not detection-limited"*, based on
v1's ceiling of 0.926 against 0.766 achieved. The conditional-linking measurement
contradicts this: the linker makes **zero** errors on pairs it can be evaluated on, and
all FP trace to missing detections. `CLAUDE.md` should be updated once the measurement is
repeated at `EVAL_N=25` on Kaggle — 3 samples of one embryo is not enough to overturn a
recorded finding on its own, but it is enough to stop acting on the old one.
