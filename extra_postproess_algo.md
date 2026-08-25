### Velocity-Aware Two-Pass Linking (`link_twopass`)

Standard frame-to-frame Hungarian matching fails when cells migrate quickly or cross paths. Velocity-aware linking resolves this by predicting future positions using estimated momentum and performing assignments in two gated stages.

```
Frame t Detections           Frame t+1 Candidates
   (Active Tracks)
         │
         ▼
[Compute Velocity: v = p(t) - p(t-1)]
         │
         ▼
[Project Position: p_pred = p(t) + 0.5 * v]
         │
         ├───► Pass 1 (Strict Gate: d ≤ 6.0 µm) ──► [Matched Links]
         │                                                ▲
         └───► Pass 2 (Loose Gate: d ≤ 8.5 µm)  ──────────┘ (Unmatched Residuals)

```

* **Step 1: Physical Scaling & Velocity Projection**
* Convert all raw voxel coordinates $(z, y, x)$ to physical micrometers using the scale vector $\mathbf{s} = [1.625, 0.40625, 0.40625]\ \mu\text{m}$.


* For an active track $i$ linked across frames $t-1 \to t$, compute its physical velocity vector:



$$\mathbf{v}_i = \mathbf{p}_i(t) - \mathbf{p}_i(t-1)$$



* Project the expected position at frame $t+1$ using velocity blend weight $\alpha = 0.5$:



$$\hat{\mathbf{p}}_i(t+1) = \mathbf{p}_i(t) + \alpha \cdot \mathbf{v}_i$$





* **Step 2: Pass 1 — Strict Hungarian Gating**
* Build an $N \times M$ Euclidean distance matrix $D_{\text{pred}}$ between predicted positions $\hat{\mathbf{p}}_i(t+1)$ and detected candidate coordinates $\mathbf{c}_j(t+1)$ in physical space.


* Apply a strict physical distance cutoff (e.g., $d_{\text{tight}} = 6.0\ \mu\text{m}$) against raw unprojected distance to prevent large jumps:



$$C_{i, j}^{(1)} = \begin{cases} D_{\text{pred}}(i, j) & \text{if } \Vert{}\mathbf{p}_i(t) - \mathbf{c}_j(t+1)\Vert{}_2 \le d_{\text{tight}} \\ \infty & \text{otherwise} \end{cases}$$



* Solve the bipartite matching globally using `scipy.optimize.linear_sum_assignment` and store verified links with cost $< \infty$.




* **Step 3: Pass 2 — Loose Residual Recovery**
* Collect unmatched track endpoints from frame $t$ and unmatched detections from frame $t+1$.


* Re-run Hungarian matching on this residual subset with an expanded threshold (e.g., $d_{\text{loose}} = 8.0\text{--}8.5\ \mu\text{m}$).




* **Step 4: State & Velocity Propagation**
* For all newly formed edges $(i \to j)$, update the stored velocity $\mathbf{v}_j = \mathbf{c}_j(t+1) - \mathbf{p}_i(t)$ to use for predicting frame $t+2$.





---

### Noise Deletion via Short-Track Pruning (`filter_short_tracks`)

High-sensitivity peak detectors pick up transient camera shot noise and optical artifacts lasting only 1 to 2 frames. Because the evaluation metric penalizes over-predicting the total number of true nodes ($T_{\text{pred}} > T_{\text{true}}$), removing these isolated spurious tracks provides a direct score boost.

```
Raw Graph:
   Track A: (t=0) ──► (t=1) ──► (t=2) ──► (t=3) ──► (t=4)  [Length = 5] -> KEEP
   Noise B: (t=2) ──► (t=3)                                [Length = 2] -> DELETE
   Noise C: (t=5)                                          [Length = 1] -> DELETE

```

* **Step 1: Connected Component Identification**
* Initialize a Disjoint-Set (Union-Find) data structure over all node IDs.


* For each directed edge $(u, v) \in \mathcal{E}$, execute `union(u, v)` to group nodes into connected track components.




* **Step 2: Component Duration Thresholding**
* Group node IDs by their root component representative.


* For each component $\mathcal{C}_k$, count its total number of member nodes.


* Set a minimum lifespan threshold (e.g., $\text{min\_len} = 4$ frames).


* Retain only components where $\vert{}\mathcal{C}_k\vert{} \ge \text{min\_len}$.




* **Step 3: Subgraph Extraction**
* Create a boolean mask of valid node IDs: $\mathcal{V}_{\text{keep}} = \bigcup_{\vert{}\mathcal{C}_k\vert{} \ge 4} \mathcal{C}_k$.


* Filter node arrays: $\mathbf{z}_{\text{new}} = \mathbf{z}[\mathcal{V}_{\text{keep}}]$, $\mathbf{y}_{\text{new}} = \mathbf{y}[\mathcal{V}_{\text{keep}}]$, $\mathbf{x}_{\text{new}} = \mathbf{x}[\mathcal{V}_{\text{keep}}]$.


* Filter edge array: keep edge $(u, v)$ if and only if $u \in \mathcal{V}_{\text{keep}}$ and $v \in \mathcal{V}_{\text{keep}}$.





---

### Trajectory Smoothing via Polynomial Line-Fitting (`linefit_smooth`)

Centroid detections fluctuate due to pixel quantization, anisotropic voxel shapes, and uneven fluorescence. Trajectory smoothing removes high-frequency spatial jitter across linear track segments without altering graph topology.

```
Voxel Centroid Jitter:
   Raw:      (•)───────( \ )───────( / )───────( • )
                         ▲           ▲
                         └── Jitter ─┘
   Fitted:   (•)─────────(•)─────────(•)─────────(•)  (1st-degree polynomial)

```

* **Step 1: Unbroken Path Extraction**
* Identify nodes that belong to simple, unbranching trajectory segments (in-degree $= 1$ and out-degree $= 1$).


* Build forward successor and backward predecessor adjacency lookups for all nodes where $\Delta t = 1$.




* **Step 2: Local Temporal Window Construction**
* For each interior node $n$ at time $t$, traverse backward and forward up to window radius $k = 2$ (total window size $\le 5$ frames: $[t-2, t-1, t, t+1, t+2]$).


* If the local track length is $< 3$ frames, leave the coordinates unmodified.




* **Step 3: Independent 1st-Degree Polynomial Regression**
* Construct time offsets $\boldsymbol{\tau} = [\tau_{-2}, \dots, \tau_0, \dots, \tau_{+2}]$ relative to current frame $t$ ($\tau_0 = 0$).


* For each spatial axis ($k \in \{z, y, x\}$), fit a linear trend line via least squares (`np.polyfit(dts, positions[:, k], deg=1)`):



$$\mathbf{p}_{\text{fit}}(t) = \arg\min_{\mathbf{a}, \mathbf{b}} \sum_{\tau} \Vert{}\mathbf{p}(t+\tau) - (\mathbf{a}\tau + \mathbf{b})\Vert{}^2$$



* Evaluate the fitted polynomial at offset $\tau = 0$ (`np.polyval(..., 0.0)`).




* **Step 4: Coordinate Blending**
* Blend raw detected coordinates with projected polynomial coordinates using smoothing weight $w = 0.8$:



$$\mathbf{p}_{\text{final}}(t) = (1 - w)\mathbf{p}_{\text{raw}}(t) + w \cdot \mathbf{p}_{\text{fit}}(t)$$






---

### Implementation & Execution Order

To avoid circular dependencies, execute these post-processing algorithms in this exact sequential pipeline:

| Stage | Function | Primary Purpose | Key Parameters |
| --- | --- | --- | --- |
| **1. Linking**<br> | `link_twopass`<br> | Velocity-projected two-pass Hungarian tracking

 | `tight_um=6.0`, `loose_um=8.0`, `vel_blend=0.5`<br> |
| **2. Pruning**<br> | `filter_short_tracks`<br> | Strip noise components to reduce over-prediction penalty

 | `min_len=4`<br> |
| **3. Smoothing**<br> | `linefit_smooth`<br> | Eliminate centroid coordinate localization jitter

 | `w=0.8`, `win=2`<br> |
| **4. Gap Repair**<br> | `recover_gap2`<br> | Interpolate 1- to 2-frame missing detections

 | `max_total_um=10.2`, `max_added_frac=0.02`<br> |