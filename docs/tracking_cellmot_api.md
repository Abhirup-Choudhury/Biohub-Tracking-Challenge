# `tracking_cellmot` — API Reference

The competition organizers ship a Python package, **`tracking-cellmot`**. The
working copy lives in `kaggle_offline/repo/` (the upstream clone
`kaggle-cell-tracking-competition/` keeps the pristine original for reference),
and it is what `.venv` and the Kaggle wheel both install. It provides dataset
I/O, the official
scoring metric, image helpers, two model architectures, and a set of runnable
scripts (train / predict / evaluate / submission conversion).

Companion doc: [`baseline_models_and_training.md`](baseline_models_and_training.md)
covers the models, dataset classes and training recipe in detail.

---

## 1. Package layout

```
kaggle_offline/repo/
├── pyproject.toml                      # package "tracking-cellmot", py>=3.11,<3.14
├── src/tracking_cellmot/
│   ├── io.py                           # dataset loading / saving (.zarr + .geff)
│   ├── metrics.py                      # official edge + combined score
│   ├── division_metrics.py             # division TP/FP/FN logic
│   ├── img_proc.py                     # normalization, resampling, NMS
│   └── models/
│       ├── temporal_unet.py            # TemporalUNet3D
│       └── simple_node_transformer.py  # SimpleNodeTransformer
├── scripts/
│   ├── dataspec.py                     # path resolution (local vs Kaggle)
│   ├── train_unet_transformer.py       # baseline training entrypoint
│   ├── predict_unet_transformer.py     # inference → .geff
│   ├── evaluate.py                     # score .geff vs .geff
│   ├── geffs_to_csv.py / csv_to_geffs.py  # submission round-trip
│   └── augmentations.py
├── visualize/                          # napari viewers (optional `viz` extra)
├── tests/                              # pytest suite incl. metric sandbox cases
└── metrics.md                          # long-form metric description
```

Install: `uv sync` (add `--extra viz` for napari). Core deps: `torch>=2.9.1`,
`tracksdata` (git main), `zarr>=3`, `scipy`, `tqdm`; `polars` and `dask` come in
transitively via tracksdata and are used directly by the package.

---

## 2. `tracking_cellmot.io` — data loading

### `DEFAULT_SCALE`
```python
DEFAULT_SCALE: tuple[float, float, float] = (1.625, 0.40625, 0.40625)  # (Z, Y, X) µm/voxel
```
Used when the zarr has no OME-NGFF `multiscales` transform.

### `Dataset` (dataclass)
Returned by `open_dataset`.

| field | type | notes |
|---|---|---|
| `path` | `Path` | dataset path without extension |
| `image` | `da.Array \| np.ndarray \| torch.Tensor \| None` | `(T, Z, Y, X)`; `None` when `load_image=False` |
| `tracks` | `td.graph.IndexedRXGraph \| None` | GT graph, only if `require_tracks=True` |
| `scale` | `tuple[float,float,float]` | current (Z,Y,X) µm/voxel |
| `original_scale` | `tuple \| None` | pre-resampling scale, set only when resampled |
| `image_shape` | `tuple[int,...]` | always populated (post-downsample) |
| `zarr_path` | `Path \| None` | path to the `.zarr` group |
| `quantiles` | `dict[str, float]` | from zarr attr `image_statistics.quantiles` |

Method: `napari_tracks() -> (np.ndarray, dict[int,int])` — converts `tracks` to
napari track format via `td.functional.to_napari_format`.

### `open_dataset(...)`
```python
open_dataset(
    ds_path,                       # Path | str, with or without .zarr/.geff suffix
    target_scale=None,             # resample to this (Z,Y,X) µm/voxel; None = no resample
    normalize=True,                # quantile normalise (uses stored quantiles if present)
    gamma=1.0,
    device="cuda",                 # device used for the normalise/resample pass
    require_tracks=False,          # load + require the paired .geff
    load_image=True,               # False = metadata + tracks only (fast, no RAM)
    downsample=None,               # (dz,dy,dx) strided indexing, affects image_shape only
) -> Dataset
```
Key behaviours:
- Raises `FileNotFoundError` if the `.zarr` is missing, or if `require_tracks`
  and the `.geff` is missing.
- Normalization is `(x - q_min) / (q_max - q_min)`, clamp ≥ 0, optional gamma,
  clamp to `[0, 4]`. It **prefers precomputed quantiles** stored in the zarr
  attrs; otherwise it computes them from a `::50` subsample.
- With `target_scale`, the volume is trilinearly resampled on GPU **and the GT
  node coordinates in `tracks` are rescaled to match**.
- `load_image=False` is the fast path used by training/prediction: you get
  `image_shape`, `zarr_path`, `scale` and `quantiles` and read frames yourself.

⚠️ `downsample` is applied to the reported `image_shape` but *not* to the
returned image array — the scripts do the strided read from zarr themselves.

### Other functions
```python
invert_time_graph(tracks, max_t=100) -> IndexedRXGraph
```
Reverses the time axis: `t → (max_t - 1) - t` and flips every edge direction.
Mutates in place. Used as a temporal augmentation.

```python
rescale_graph_to_original(graph, original_scale) -> BaseGraph
```
Inverts isotropic resampling on node coordinates (divides by `scale/scale.min()`).

```python
save_graph(graph, output_path, overwrite=True) -> None
```
Writes a tracksdata graph to `.geff` (forces the extension, creates parents,
removes any existing file/dir when `overwrite`).

```python
list_datasets(data_dir, require_geff=True) -> list[Path]
```
Sorted dataset stems (paths without extension); with `require_geff=True` only
those that have a paired `.geff`.

---

## 3. `tracking_cellmot.metrics` — the official score

### Constants
```python
ADJUSTMENT_ALPHA        = 0.1   # over-detection penalty coefficient
SCORE_DIVISION_WEIGHT   = 0.1   # weight of division Jaccard in the final score
COUNT_COLUMNS  = (edge_tp, edge_fp, edge_fn, division_tp, division_fp, division_fn, num_pred_nodes)
METRIC_COLUMNS = COUNT_COLUMNS + (node_recall, total_node_ratio, edge_jaccard, adj_edge_jaccard)
```

### Result types
```python
EvaluationResult(edge_tp, edge_fp, edge_fn,
                 division_tp, division_fp, division_fn,
                 num_pred_nodes)          # NamedTuple, raw counts for one sample

DatasetsResult(edge_jaccard, division_jaccard, score)   # NamedTuple, micro-averaged
```

### `evaluate(graph, gt_graph, scale=None, max_distance=7.0) -> EvaluationResult`
The single-sample entry point.
- Matches nodes with `tracksdata.metrics.DistanceMatching(max_distance, scale)`
  — optimal bipartite assignment on scaled centroid distance, per timepoint.
- **Side effect:** matching attributes are written onto `graph` in place. If the
  graph was already matched, it warns and resets before rematching.
- An edge is TP when both endpoints match GT nodes joined by a GT edge.
- Sparse-GT handling: a predicted edge only counts as FP if at least one endpoint
  matched an annotated GT node with a GT edge (`out_valid | in_valid`), so edges
  between unannotated cells are ignored rather than punished.
- Sanitisation performed before counting:
  - duplicate `(source, target)` edges deduped (matched copy kept);
  - non-consecutive edges dropped (only `t_target == t_source + 1` survives);
  - merges collapsed — several predicted edges mapping onto one GT edge keep the
    lowest edge id (warns);
  - out-degree capped at 2 per node (warns).
- Returns `0.0` score / all-FN counts when the predicted graph has no nodes or edges.

### `evaluate_datasets(graph_pairs, scale=None, max_distance=7.0) -> DatasetsResult`
Runs `evaluate` on each `(pred, gt)` pair, **sums** the counts, then computes
Jaccards. `score = edge_jaccard + 0.1 * division_jaccard` (division term dropped
if no divisions exist anywhere). Note this is the *micro-averaged* variant — it
does **not** apply the over-detection penalty.

### `node_recall(graph, gt_graph) -> float`
Fraction of GT nodes matched by some predicted node. Requires the graph to have
been matched already (e.g. by `evaluate`).

### `per_sample_metrics(er, n_total, node_recall) -> dict`
Derives the penalised per-sample row:
```
total_node_ratio = (num_pred_nodes - n_total) / n_total
edge_jaccard     = TP / (TP + FP + FN)
adj_edge_jaccard = max(0, edge_jaccard * (1 - 0.1 * total_node_ratio))
```
`n_total` is the GEFF metadata field `estimated_number_of_nodes`; pass `nan` if
unavailable (then `adj_edge_jaccard` is `nan`).

### `summarise(rows) -> dict`
Run-level aggregation, and **this is the leaderboard-equivalent number**:
- `edge_jaccard`, `division_jaccard`: micro-averaged (counts summed first);
- `adj_edge_jaccard`: per-sample adjusted Jaccard **weight-averaged** by
  `w_i = TP_i + FP_i + FN_i`;
- `score = adj_edge_jaccard + 0.1 * division_jaccard`;
- also returns `n`, `n_adj`, `node_recall`, and the division counts.

`nan_metrics_row()` returns an all-NaN row for failed samples.

---

## 4. `tracking_cellmot.division_metrics` — division scoring

A division is a node with ≥ 2 outgoing edges. Scoring is topological, not
positional, and tolerant of the prediction splitting a frame early or late.

```python
DivisionCounts(tp, fn, fp)                         # NamedTuple
DivisionScores(scores, tp_forks, fp_forks)         # NamedTuple; scores: {gt_div_node: 0|1}

extract_divisions(graph) -> dict[int, BaseGraph]
match_divisions(pred_graph, gt_graph, scale=None, max_distance=7.0) -> dict[int, BaseGraph]
score_divisions(pred_graph, gt_graph, scale=None, max_distance=7.0) -> DivisionScores
count_matched_pred_divisions(...)
evaluate_divisions(pred_graph, gt_graph, scale=None, max_distance=7.0) -> DivisionCounts
```

- `extract_divisions` cuts each GT division into a local window:
  `parent → divider → {child1, child2} → grandchildren`.
- `match_divisions` matches a **fresh copy** of the prediction against each GT
  division window independently, so matchings can't interfere.
- `score_divisions` accepts a predicted fork only when its local topology has a
  matched parent plus evidence from both GT daughter lineages on *distinct*
  predicted child branches; unmatched children may fall back to unambiguous
  grandchild evidence. A maximum-cardinality bipartite matching then ensures one
  fork ↔ one GT division. Rejected and unpaired forks become FPs.
- `evaluate_divisions` is what `metrics.evaluate` calls internally.

---

## 5. `tracking_cellmot.img_proc` — image helpers

```python
quantile_normalize(image, gamma=1.0, subsample_factor=50,
                   q_min=0.001, q_max=0.999, clip_min=0.0, clip_max=4.0) -> np.ndarray
min_max_normalize(image) -> np.ndarray

rescale_coords_to_isotropic(coords, scale) -> np.ndarray    # coords is (N,4) [t,z,y,x]
rescale_coords_from_isotropic(coords, scale) -> np.ndarray
resample_image_to_isotropic(image, scale, target_scale=None) -> np.ndarray  # (T,Z,Y,X), GPU

nms_3d(coords, scores, min_distance, scale) -> np.ndarray   # indices to keep
```
`nms_3d` sorts by score descending and suppresses neighbours within
`min_distance` in **physical** units (coords multiplied by `scale`).
`resample_image_to_isotropic` hard-requires CUDA (`.cuda()`).

---

## 6. `tracking_cellmot.models`

```python
from tracking_cellmot.models import TemporalUNet3D, SimpleNodeTransformer
```
Full description in the companion doc. Signatures:

```python
TemporalUNet3D(in_channels=1, out_channels=32, layers=(32,64,128),
               gradient_checkpointing=True, skip_fullres_temporal=True)
# forward: (B, T, C_in, Z, Y, X) -> (B, T, C_out, Z, Y, X)

SimpleNodeTransformer(feat_dim=33, hidden_dim=128, n_heads=4, n_blocks=4,
                      mlp_ratio=2.0, dropout=0.3, pair_chunk_size=32)
# forward(feat_t, feat_t1, coords_t, coords_t1, mask_t=None, mask_t1=None)
#   -> edge logits (N_t, N_t1) or (B, N_t, N_t1)
```

---

## 7. Scripts (also importable as modules)

`scripts/` is not a package — the scripts add their own directory to
`sys.path`, so import them by running from the repo root.

### `dataspec.py` — path resolution
```python
DATASET_PATH      # resolved dataset dir
PREDICTIONS_PATH  # <repo>/predictions
RESULTS_PATH      # <repo>/results
WEIGHTS_PATH      # <repo>/weights
USERNAME, INTERACTIVE
```
`DATASET_PATH` priority: `$CELLMOT_DATA_DIR` → the Kaggle mount
`/kaggle/input/competitions/biohub-cell-tracking-during-development/train` →
local `./data/train`. Every script also takes `--data-dir`.

### `train_unet_transformer.py`
```bash
uv run python scripts/train_unet_transformer.py --data-dir data/train --split 0 --epochs 3
```
Public API: `train(...)`, `train_epoch(...)`, `evaluate(...)`,
`UNetNodeTransformer`, `FrameWindowDataset`, `load_dataset_windows`,
`extract_pos_features`, `detect_and_match`, `compute_loss`,
`compute_detection_loss`, `build_matched_edge_targets`, `_POS_EMBED_DIM`.

### `predict_unet_transformer.py`
```bash
uv run python scripts/predict_unet_transformer.py --method baseline --split 0
```
Public API: `PredictConfig`, `load_model`, `predict_video`, `predict`,
`build_graph`, `pool_kernel_from_um`, `_detect_cells_pooled`.
Writes one `.geff` per test dataset into
`predictions/<user>/<method>/split_<fold>/`. `--evaluate` scores immediately after.

### `evaluate.py`
```bash
uv run python scripts/evaluate.py --pred-dir out_geffs --gt-dir data/train
```
```python
evaluate_pairs(pred_dir, gt_dir, max_distance=7.0) -> (rows, skipped)
evaluate_run(run, max_distance=7.0) -> rows
```
Scores only datasets present in **both** directories. No images are loaded — the
voxel scale is read from zarr metadata (falling back to `DEFAULT_SCALE`) and
`estimated_number_of_nodes` from the GEFF metadata. Prints the `summarise()` line.

### `geffs_to_csv.py` / `csv_to_geffs.py`
```python
geffs_to_csv(in_dir, csv_path) -> Path
csv_to_geffs(csv_path, out_dir, overwrite=True) -> list[Path]
graph_to_rows(graph, name) -> pl.DataFrame
build_graph_from_rows(node_rows, edge_rows) -> InMemoryGraph
```
Submission schema: `id, dataset, row_type, node_id, t, z, y, x, source_id, target_id`
with node rows first, then edge rows, per dataset. Unused fields are `-1`;
coordinates are rounded to int, so the round-trip is exact.
`csv_to_geffs` remaps CSV `node_id`s because tracksdata assigns fresh ids.

### `augmentations.py`
```python
brightness_augment(imgs, coords, masks, *, rng, shift_range=0.1)
flip_augment(imgs, coords, masks, *, rng)   # 8 axis-aligned symmetries, coords flipped too
```
Signature contract: `(imgs, coords, masks, *, rng) -> (imgs, coords, masks)` —
write your own augmentation to match and drop it into the list.

### `visualize/`
`visualize_ground_truth.py` and `visualize_predictions.py` (napari,
TP/FP/FN edge colour-coding). Needs `uv sync --extra viz`.

---

## 8. Minimal end-to-end usage

```python
from tracking_cellmot.io import open_dataset, save_graph
from tracking_cellmot.metrics import evaluate, node_recall, per_sample_metrics, summarise
import polars as pl, tracksdata as td

# 1. Load
ds = open_dataset("data/train/44b6_0049_0438_1330_1273",
                  normalize=True, require_tracks=True)
ds.image.shape   # (T, Z, Y, X)
ds.scale         # (1.625, 0.40625, 0.40625)

# 2. Build a prediction graph
g = td.graph.InMemoryGraph()
for key in ("z", "y", "x"):
    g.add_node_attr_key(key, pl.Float64, 0.0)
n0 = g.add_node({"t": 0, "z": 0.0, "y": 10.0, "x": 20.0})
n1 = g.add_node({"t": 1, "z": 0.0, "y": 11.0, "x": 21.0})
g.add_edge(n0, n1, {})            # a division = one parent with two out-edges

# 3. Score (mutates g with match attrs)
er = evaluate(g, ds.tracks, scale=ds.scale)
row = per_sample_metrics(er, n_total=float("nan"), node_recall=node_recall(g, ds.tracks))
print(summarise([row]))

# 4. Persist
save_graph(g, "predictions/mine/sample.geff")
```

Submission round trip:
```bash
uv run python scripts/predict_unet_transformer.py --method baseline --split 0
uv run python scripts/geffs_to_csv.py --in-dir predictions/$USER/baseline/split_0 --csv submission.csv
uv run python scripts/csv_to_geffs.py --csv submission.csv --out-dir out_geffs
uv run python scripts/evaluate.py --pred-dir out_geffs --gt-dir data/train
```

---

## 9. Gotchas worth knowing

1. **`evaluate` mutates the predicted graph** (writes match attributes). Pass a
   copy if you need to score it twice with different settings.
2. **Two different "scores" exist.** `evaluate_datasets(...).score` is a plain
   micro-average; the leaderboard-equivalent number is `summarise(...)["score"]`,
   which applies the over-detection penalty and weight-averages per sample.
3. **Over-detecting nodes is penalised** through `total_node_ratio`, so blanketing
   the volume with detections hurts even when edge Jaccard looks fine.
4. **Scores can exceed 1.0** — by design, given sparse GT and the adjustment term.
5. **Quantiles must exist in the zarr attrs** for the train/predict scripts —
   both raise `ValueError` if `image_statistics.quantiles` lacks `0.001`/`0.999`.
6. **`max_distance=7.0` µm** with scale `(1.625, 0.40625, 0.40625)` is the
   matching tolerance; always pass `scale` or distances will be wrong.
7. **CUDA assumed** in several places (`open_dataset(device="cuda")` default,
   `resample_image_to_isotropic`, `torch.cuda.synchronize()` in `train_epoch`).
8. **Edges must connect consecutive frames** (`t+1`); anything else is silently
   dropped by the metric, as are out-degree-3+ edges.
