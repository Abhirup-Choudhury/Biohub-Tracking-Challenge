# Baseline Models, Dataset Classes & Training Recipe

What the organizers actually ship as a working baseline, as it lives in your
working copy `kaggle_offline/repo/`: two model architectures, the model that
glues them together, the data pipeline, the loss design, the training loop, and
the inference/post-processing path.

Companion doc: [`tracking_cellmot_api.md`](tracking_cellmot_api.md) for the
library API surface.

**One-line summary of the method:** a 3D U-Net with temporal attention produces
per-voxel features plus a detection heatmap; cell centres come from local-max
suppression; features pooled at those centres feed a cross-attention transformer
that scores every `(t, t+1)` node pair. Detection and linking are trained jointly,
supervised only where sparse GT exists.

---

## Part 1 — Models

### 1.1 `TemporalUNet3D`
`src/tracking_cellmot/models/temporal_unet.py`

```python
TemporalUNet3D(
    in_channels=1,
    out_channels=32,
    layers=(32, 64, 128),          # encoder widths, shallow → deep
    gradient_checkpointing=True,
    skip_fullres_temporal=True,
)
# forward: (B, T, C_in, Z, Y, X) -> (B, T, C_out, Z, Y, X)
```

Structure:
- **Conv block** = `Conv3d(3³, bias=False) → BatchNorm3d → ReLU`, twice.
- **Encoder**: one conv block per entry in `layers`; `MaxPool3d(2)` before every
  stage except the first. Requires ≥ 2 stages.
- **Temporal attention** after each encoder stage: `_TemporalAttention` reshapes
  `(B, T, C, Z, Y, X)` to `(B·S, T, C)` where `S = Z·Y·X`, LayerNorms, runs
  `nn.MultiheadAttention(C, 4 heads)` **across time per voxel**, and adds the
  result residually. Every voxel attends to itself across the window.
- **`skip_fullres_temporal=True`** replaces the stage-0 temporal block with
  `Identity` — per-voxel attention at full resolution dominates memory and
  runtime; the docstring claims ~3× speedup and ~30% less memory for negligible
  quality loss.
- **Decoder**: trilinear `Upsample(2)`, size-corrected with `F.interpolate` if
  shapes disagree, concat with the skip, conv block.
- **Head**: `Conv3d(layers[0], out_channels, 1)`.
- **Gradient checkpointing** wraps encoder/decoder conv blocks during training only.

Internally the batch and time axes are folded (`B·T`) for the convolutions and
unfolded for the temporal attention — so the convs are 2.5D-agnostic and all
temporal mixing happens in the attention blocks.

### 1.2 `SimpleNodeTransformer`
`src/tracking_cellmot/models/simple_node_transformer.py`

```python
SimpleNodeTransformer(
    feat_dim=33, hidden_dim=128, n_heads=4, n_blocks=4,
    mlp_ratio=2.0, dropout=0.3, pair_chunk_size=32,
)
forward(feat_t, feat_t1, coords_t, coords_t1, mask_t=None, mask_t1=None)
# -> (N_t, N_t1) or (B, N_t, N_t1) edge logits
```

- `Linear(feat_dim → hidden) → LayerNorm` projects both frames' node features.
- `n_blocks` × **bidirectional cross-attention**: within each block, `q` (frame t)
  attends to `k` (frame t+1), then `k` attends to the *updated* `q`. Each
  `CrossAttentionBlock` is pre-norm cross-attention + residual, then GELU MLP +
  residual, with dropout. Padding masks are honoured via `key_padding_mask`.
- **Pair scoring**: for every `(i, j)`, concatenate `[q_i, k_j, (coords_i − coords_j)/100]`
  → MLP `(2H+3) → H → H/2 → 1`. The relative-position term is the only explicit
  geometric prior.
- **Chunking**: pairs are built in chunks of `pair_chunk_size` rows and each chunk
  is gradient-checkpointed, keeping the `(B, N_t, N_t1, 2H+3)` tensor from ever
  materialising in full. Important — that tensor is tens of GB for realistic N.
- Accepts unbatched `(N, D)` input and squeezes the batch dim back out.

### 1.3 `UNetNodeTransformer` (the actual trained model)
`scripts/train_unet_transformer.py`

Wraps both plus a detection head:

```python
UNetNodeTransformer(unet, unet_out_channels, pos_feat_dim,
                    hidden_dim=128, n_heads=4, n_blocks=4, dropout=0.3)
```
- `self.detect_head = Conv3d(unet_out_channels, 1, kernel_size=1)`
- `self.transformer = SimpleNodeTransformer(feat_dim=unet_out_channels + pos_feat_dim, ...)`
  → with defaults, `32 + 32 = 64`.

Methods:
| method | role |
|---|---|
| `encode(imgs)` | `(B, W, *spatial)` → `(unet_out (B,W,C,*sp), det_logits list of W × (B,1,*sp))` |
| `detect(frame)` | single frame → detection logits; duplicates the frame into a fake pair so the temporal U-Net can run |
| `_index_features(feat_maps, coords, mask)` | integer-index (round+clamp) the feature map at node positions; padded slots → zeros |
| `predict_edges(...)` | concat U-Net features with positional embeddings, run the transformer |

**Gradient flow note:** `_index_features` back-props through the *feature map
values* but not through the coordinates — integer indexing is non-differentiable
w.r.t. position. Detection localisation is learned solely through the detection
loss, never through the linking loss.

Positional features: `extract_pos_features` (numpy) / `_pos_embed_torch` (torch)
produce sinusoidal embeddings for each of `t, z, y, x`, normalised by image
shape, with `_POS_EMBED_DIM = 8` per axis → **32 dims total** (sin half + cos half
over `2**k · π` frequencies).

---

## Part 2 — Dataset classes & data pipeline

### 2.1 `VideoMeta` (frozen dataclass)
Lightweight per-video record so no image data lives in RAM:
`zarr_path`, `image_shape` (post-downsample), `downsample`, `voxel_size`
(`scale × downsample`), `q_low` (0.001 quantile), `q_high` (0.999 quantile).

### 2.2 `FrameWindowData` (frozen dataclass)
Metadata for one window of `W` consecutive frames — **no pixels**:
`t_start`, `n_frames`, `pos_feats` (W × `(N_i, D)`), `coords` (W × `(N_i, 3)`),
`node_counts`, `targets` (W−1 transition matrices).

### 2.3 `get_window_data(...)`
Builds a `FrameWindowData` from the GT graph for frames `[t_start, t_start+W)`.
Coordinates are divided by `downsample` to match the downsampled grid.
**Returns `None` if any frame in the window has zero GT nodes** — those windows
are simply dropped from training.

`compute_gt_transition_matrix(ids_t, ids_t1, edge_attrs)` builds the `(N_t, N_t1)`
binary target directly as a float32 torch tensor.

### 2.4 `load_dataset_windows(ds_path, window_size=2, invert_time=False, max_frames=None, downsample=(1,1,1))`
Uses `open_dataset(load_image=False, require_tracks=True)` — metadata + GT only.
**Raises `ValueError` if the zarr attrs lack `image_statistics.quantiles` at
`0.001`/`0.999`.** Optionally inverts time (`invert_time_graph`) or truncates to
`max_frames`. Returns `(VideoMeta, list[FrameWindowData])`.

### 2.5 `pad_window(window, max_nodes)`
Pads to a fixed `max_nodes` M: `pos_feats (W,M,D)`, `coords (W,M,3)`,
`masks (W,M) bool`, `targets (W-1,M,M)`, `node_counts (W,)`.

### 2.6 `FrameWindowDataset(torch.utils.data.Dataset)`
```python
FrameWindowDataset(video_data, max_nodes=None, augmentations=None)
# video_data: list[(VideoMeta, list[FrameWindowData])]
```
`max_nodes` defaults to the max over all windows; in `train()` it is computed
across **train + test together** so both loaders agree.

`__getitem__` — this is where I/O happens:
1. `zarr.open_group(...)["0"]`, read `z[t_start:t_start+W, ::dz, ::dy, ::dx]` —
   **spatial downsampling happens at I/O time**, so only the strided voxels are read.
2. Normalise: `(raw - q_low) / (q_high - q_low + 1e-6)`, clamp ≥ 0. Note: no
   upper clamp here, unlike `img_proc.quantile_normalize`.
3. `F.interpolate` trilinear if the strided shape doesn't match `image_shape`.
4. Apply augmentations in order (each may mutate coords/masks).
5. Return the padded metadata plus `imgs` **as `.half()`**, `image_shape`,
   `voxel_size`, `downsample`.

Because workers open zarr themselves, this parallelises cleanly across
`num_workers` with no full-video tensor in memory.

### 2.7 Augmentations
`scripts/augmentations.py`, default list `[brightness_augment, flip_augment]`:
- **`brightness_augment`** — additive shift uniform in `[-0.1, 0.1]`; coords untouched.
- **`flip_augment`** — each of Z/Y/X flipped independently with p=0.5 (8 equally
  likely symmetries); flips the image *and* the real (non-padded) coordinates,
  cloning coords so the dataset isn't mutated.

Contract for custom augmentations: `(imgs, coords, masks, *, rng) -> (imgs, coords, masks)`.

Not used by default but available: `invert_time` in `load_dataset_windows` (time-reversal).

---

## Part 3 — Losses

### 3.1 Edge loss — `compute_loss(logits, target)`
```python
probs = softmax(logits, dim=0)          # dim=0 — over source nodes
bce   = F.binary_cross_entropy(probs, target, reduction="none")
p_t   = probs*target + (1-probs)*(1-target)
loss  = ((1 - p_t) ** 2) * bce          # focal-style, gamma = 2
mask  = active_rows[:, None] | active_cols[None, :]
return loss[mask].mean()
```
Three design choices matter:
1. **`softmax(dim=0)` is deliberate.** Normalising over sources means a cell at
   `t+1` competes for one parent — merges are structurally discouraged — while a
   cell at `t` may keep two children, so **divisions remain expressible**.
2. **Focal weighting** `(1 - p_t)²` down-weights easy pairs, which dominate.
3. **Sparse supervision.** `mask` is the union of rows and columns that have any
   GT edge; everything else — unannotated cells, background detections — is
   excluded from the loss entirely. Returns a zero tensor if nothing is active.

A `div_rows` weight hook exists (rows with >1 target) but is currently set to
`1.0`, i.e. a no-op — an obvious lever for boosting the division term.

`compute_batch_loss` slices out each batch item's real (unpadded) region and
averages the per-item losses.

### 3.2 Detection loss — `compute_detection_loss(det_logits, coords, mask, neg_weight=0.1)`
BCE-with-logits on a `(B, Z, Y, X)` target where **only the exact GT centroid
voxels are 1**. Per-sample normalisation: positives weighted `1/n_pos`, negatives
`neg_weight/n_neg`, summed then divided by B — so positive and negative terms
each contribute unit magnitude before `neg_weight` scaling. Warns when GT nodes
collapse onto duplicate voxels after downsampling (they become undetectable).

Because the GT is sparse, unannotated real cells are pushed toward *negative* —
the detector is deliberately mis-calibrated, which is why inference uses a very
high threshold (see §5).

### 3.3 Combined
```python
loss = edge_loss + det_loss_weight * det_loss
```

---

## Part 4 — The training loop

### 4.1 Per-iteration flow (`train_epoch`)
1. Move batch to GPU (`imgs` cast to float32 from the half-precision loader tensor).
2. `unet_out, det_logits = model.encode(imgs)`.
3. Detection loss averaged over all `W` frames.
4. **Per frame: `detect_and_match(...)`** — this is the interesting part.
5. **Per consecutive pair**: build matched edge targets, run `predict_edges`,
   accumulate `compute_batch_loss`. Edge loss = mean over the `W−1` pairs.
6. `loss.backward()`, `clip_grad_norm_(1.0)`, `optimizer.step()`.
7. Prints a data/forward/backward timing breakdown at epoch end.

### 4.2 `detect_and_match(...)` — training on *its own* detections
```python
detect_and_match(det_logits, gt_coords, mask, image_shape,
                 det_threshold=0.3, pool_kernel_um=5.0, max_match_distance=5.0,
                 voxel_size=None, frame_index=0, window_size=None)
-> (coords, pos, mask, matches)
```
- Local-max peaks: `F.max_pool3d(det_logits, k, stride=1, padding=k//2)`, keep
  voxels where `logits == pooled and logits > det_threshold`. The kernel is
  derived from `pool_kernel_um` divided by the physical `voxel_size` per axis,
  forced odd.
- Greedy nearest-neighbour matching of detections → GT in **physical units**
  (`torch.cdist(det*vs, gt*vs)`), processed in ascending distance order, one GT
  per detection, cut off at `max_match_distance` (5 µm).
- Pads to `max_det`, builds positional embeddings using **window-relative time**
  (`frame_index` normalised by `window_size`, not the absolute frame index).

So the linker is trained on real detector output — including its false positives
and misses — rather than on GT nodes. That's the key reason the pipeline is
described as end-to-end.

`build_matched_edge_targets(match_t, match_t1, gt_target, max_det_t, max_det_t1)`
projects the GT transition matrix into detection space: an entry is 1 only when
*both* detections matched GT nodes that are GT-connected.

### 4.3 Validation & checkpointing (`evaluate` in the training script)
Same detect → match → predict path, `torch.no_grad()`. Returns
`(avg_loss, accuracy, node_recall)` where accuracy uses `probs > 0.5` inside the
active mask and node recall is matched GT nodes / total GT nodes.

**Model selection metric: `score = test_acc * test_recall`**, saved (with `>=`,
so ties overwrite) to `weights/<method>/split_<fold>/edge_predictor_best.pth`.
Note this is *not* the competition metric — it is a cheap proxy.
Any `unet.module.` DataParallel prefix is stripped on save.

`config.json` is written next to the weights with `unet_out_channels`,
`unet_layers`, `downsample`, `window_size`, `pool_kernel_um` so the prediction
script can rebuild the architecture.

### 4.4 Splits
`--splits` points to a JSON list of `{"split": i, "train": [...], "test": [...]}`.
If the file is absent, a deterministic seed-0 90/10 split is generated from the
`.zarr`/`.geff` pairs in `--data-dir` (matching the public notebook).
`--debug-video` bypasses splits entirely and trains/evaluates on one video
(overfitting sanity check).

### 4.5 Multi-GPU
With >1 visible GPU and `--data-parallel` (default on), **only the U-Net** is
wrapped in `nn.DataParallel`; the detection head and transformer stay on `cuda:0`.
`--single-gpu` disables it. On Kaggle this expects the "GPU T4 x2" accelerator.

---

## Part 5 — Hyperparameters

### Training defaults (`train()` signature vs CLI, where they differ)

| Parameter | `train()` default | CLI default | Note |
|---|---|---|---|
| `n_epochs` | 50 | 50 | baseline release was **not** trained to convergence |
| `lr` | 1e-3 | **1e-4** | CLI wins in practice |
| `batch_size` | 16 | 16 | all images in a fold must share spatial shape if >1 |
| `num_workers` | 4 | **8** | |
| `unet_out_channels` | 32 | 32 | |
| `unet_layers` | `[32,64,128]` | `"32,64,128"` | |
| `downsample` | `(1,4,4)` | `"1,4,4"` | Z kept, XY 4× — data is anisotropic |
| `det_loss_weight` | 1e1 | **1e0** | CLI help text says 1e1; actual default is 1e0 |
| `det_neg_weight` | 1e-2 | 1e-2 | |
| `window_size` | 2 | 2 | consecutive frames per window |
| `pool_kernel_um` | 5.0 | 5.0 | training-time NMS distance |
| `augmentations` | `[brightness, flip]` | — | not CLI-exposed |
| `max_iters` | `None` | `None` | cycles the loader when set |
| `data_parallel` | `True` | `True` | |

Optimizer: `AdamW`. No LR schedule, no weight-decay tuning, no AMP autocast
(images are stored half but cast to float32 before the forward pass).
`--unet-weights` loads pretrained U-Net weights with `strict=False`.

Other fixed constants: `_POS_EMBED_DIM = 8` (→ 32 pos dims), transformer
`hidden_dim=128 / n_heads=4 / n_blocks=4 / dropout=0.3`, detection
`det_threshold=0.3` and `max_match_distance=5.0` µm **during training**.

### Inference (`PredictConfig`)

| Field | Default | Note |
|---|---|---|
| `det_threshold` | 0.5 (dataclass) / **0.99** (CLI) | CLI help: the detector is poorly calibrated because GT is sparse, so a high threshold protects precision. **Sweep this.** |
| `det_tta` | `True` | flip-Y, flip-X, flip-XY; logits averaged over 4. Z is excluded — ~4× coarser, flipping it would be out of distribution |
| `pool_kernel_um` | 3.0 | vs 5.0 at training time |
| `edge_activation` | `"softmax"` | or `"sigmoid"` |
| `threshold` | 0.5 | minimum edge probability |
| `max_parents_per_node` | 1 (when ILP off) | |
| `max_children_per_node` | 2 (when ILP off) | 2 = divisions allowed |
| `use_ilp` | `False` | when on, greedy limits are left `None` and the ILP handles constraints |
| `ilp_edge_weight` | −1.0 | |
| `ilp_appearance_weight` | 0.1 | |
| `ilp_disappearance_weight` | 0.1 | |
| `ilp_division_weight` | 1.0 | lower ⇒ more splits |

---

## Part 6 — Inference path (`predict_video`)

1. `open_dataset(load_image=False)`, read quantiles, open the zarr array directly.
2. Sliding windows of `W` frames with **stride `W−1`**, so every consecutive pair
   is covered exactly once; a final window is appended if needed to cover `(T−2, T−1)`.
3. Load + normalise frames (same quantile transform as training), `model.encode`.
4. Optional detection TTA (flip-Y/X/XY, average the 4 logit maps).
5. `_detect_cells_pooled` per frame, deduped across windows via `seen_frames`:
   max-pool local maxima with `sigmoid(logits) > det_threshold`, kernel from
   `pool_kernel_from_um(cfg.pool_kernel_um, voxel_size)`.
6. Per pair: index U-Net features at detections, build window-relative positional
   features, `predict_edges`, apply softmax (dim=0) or sigmoid.
7. **Greedy assignment**: sort candidate `(prob, i, j)` above `threshold`
   descending, accept while respecting `max_children_per_node` /
   `max_parents_per_node`. Edge `edge_prob` and `edge_dist` are stored.
8. Scale coordinates back to original resolution (`coords[:, 1:] *= downsample`),
   cast to `int16`.
9. `build_graph(coords, edges)` → `InMemoryGraph` (avoids `add_node_attr_key`
   float-default dtype quirk by declaring z/y/x explicitly).
10. Optional `td.solvers.ILPSolver` post-processing for global, flow-consistent
    linking (needs `pyscipopt`).
11. `save_graph` → one `.geff` per dataset.

---

## Part 7 — Reproducing the baseline

```bash
uv sync

# Train (this exact command produced the public UNet baseline notebook weights)
uv run python scripts/train_unet_transformer.py --data-dir data/train --split 0 --epochs 3

# Predict
uv run python scripts/predict_unet_transformer.py --method baseline --split 0

# Score
uv run python scripts/evaluate.py \
    --pred-dir predictions/$USER/baseline/split_0 --gt-dir data/train
```

The README states plainly that the released model was **not trained to
convergence** — "expect gains from training longer."

---

## Part 8 — Where the headroom is

Observations from reading the code, roughly in order of expected payoff:

1. **Train longer.** 3 epochs shipped; the default is 50 and there's no schedule.
2. **Sweep `det_threshold`.** The detector is knowingly mis-calibrated by sparse
   GT, the dataclass default (0.5) and CLI default (0.99) disagree, and node
   over-prediction is penalised by `total_node_ratio` in the metric. This single
   knob moves both terms of the score.
3. **The division weight in `compute_loss` is a no-op** (`weight[div_rows] = 1.0`).
   Divisions are 10% of the score and are the hardest events; raising it is a
   one-line experiment.
4. **`window_size=2`.** The temporal attention is built for longer windows;
   `W > 2` gives the U-Net more temporal context and amortises encoding across
   more pairs.
5. **Greedy linking vs ILP.** `use_ilp` is off by default. Global flow-consistent
   assignment is exactly what a Jaccard-on-edges metric rewards.
6. **`downsample=(1,4,4)`** throws away 16× of the XY signal. Cells whose GT
   centroids collapse to the same voxel after downsampling are flagged as
   undetectable by a warning in the detection loss.
7. **Model selection uses `acc * recall`**, not the competition metric. Selecting
   on `summarise(...)["score"]` over a validation split would align checkpointing
   with the leaderboard.
8. **Detection localisation never learns from the linking loss** — integer
   indexing blocks that gradient. Soft/trilinear feature sampling would open it.
9. **No AMP autocast, no LR schedule, no weight decay tuning** — standard
   throughput and convergence wins left on the table.
10. **`train()`'s `lr=1e-3` vs CLI `1e-4`** and `det_loss_weight` 1e1 vs 1e0 are
    inconsistent; worth pinning deliberately rather than inheriting.
