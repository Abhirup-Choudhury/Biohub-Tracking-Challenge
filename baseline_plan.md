Here is the complete, step-by-step execution plan for your tracking pipeline, structured logically from preprocessing to advanced linking and optimization.

---

### Step 1: Volumetric Preprocessing & Normalization

1. **Dynamic Range Normalization:**
* Compute the $1^{\text{st}}$ and $99.7^{\text{th}}$ percentiles of intensity for each 3D volume to strip out hot sensor pixels and extreme outliers.
* Clip and rescale the voxel values to $[0.0, 1.0]$.


2. **Anisotropy Accounting:**
* Define the physical voxel scale vector: $\mathbf{s} = [1.625, 0.40625, 0.40625]\ \mu\text{m}$.
* Calculate anisotropic filter sigmas: $\boldsymbol{\sigma} = \frac{r_{\mu\text{m}}}{\mathbf{s}}$ to ensure all blur kernels represent true spherical physical radii rather than distorted voxel cubes.



---

### Step 2: Centroid Detection (Single DoG $\to$ Multi-Scale DoG)

```
[Normalized 3D Volume]
       │
       ├───► Scale 1: DoG(σ_small1, σ_large1) ──┐
       ├───► Scale 2: DoG(σ_small2, σ_large2) ──┼──► [Point-wise Max] ──► [3D NMS] ──► [Centroids (z,y,x)]
       └───► Scale 3: DoG(σ_small3, σ_large3) ──┘

```

1. **Baseline Detection (Single-Scale DoG):**
* Convolve the volume with a small Gaussian ($\sigma_{\text{small}} \approx 1.5\ \mu\text{m}$) and a large Gaussian ($\sigma_{\text{large}} \approx 4.0\ \mu\text{m}$).
* Subtract them: $D = G_{\text{small}} - G_{\text{large}}$.


2. **Upgraded Detection (Multi-Scale DoG):**
* Define a bank of scale pairs (e.g., $[1.5, 4.0]\ \mu\text{m}$ for compact cells, $[2.2, 5.5]\ \mu\text{m}$ for elongated pre-division cells).
* Compute the DoG response for each pair and take the point-wise maximum across all scales:

$$D_{\text{multi}}(\mathbf{x}) = \max_{k} D_k(\mathbf{x})$$




3. **3D Non-Maximum Suppression (Peak Picking):**
* Apply a 3D maximum filter using an ellipsoidal footprint with radius $r_{\text{min}} \approx 3.0\ \mu\text{m}$.
* Keep coordinates where $D_{\text{multi}} == \text{local\_max}$, $D_{\text{multi}} \ge \tau_{\text{rel}}$ (e.g., $0.04$), and raw intensity is above background noise.


4. **Sub-Voxel Centroid Refinement:**
* Around each candidate peak, compute the intensity-weighted center of mass in a small $3\times 3\times 3$ neighborhood on the raw volume to achieve sub-voxel spatial accuracy.



---

### Step 3: Temporal Linking — Option A (Hungarian Matching Baseline)

1. **Physical Distance Matrix:**
* For consecutive frames $t$ and $t+1$, compute pairwise scaled Euclidean distances:

$$d(u, v) = \sqrt{(1.625 \cdot \Delta z)^2 + (0.40625 \cdot \Delta y)^2 + (0.40625 \cdot \Delta x)^2}$$




2. **Gating & Bipartite Matching ($1 \to 1$):**
* Gate distances above a physical threshold (e.g., $d_{\text{max}} = 8.0\ \mu\text{m}$) with a large penalty cost.
* Run `scipy.optimize.linear_sum_assignment` to find the globally minimal distance assignment.
* Create directed edges $(u \to v)$ for matched pairs within $d_{\text{max}}$.


3. **Optional Mitosis Extension (Heuristic 2-Pass):**
* For detections at $t+1$ left unmatched after Pass 1, find their closest assigned parent at frame $t$.
* If the distance is within a strict division radius ($d \le 5.0\ \mu\text{m}$), attach a second outgoing edge from that parent.



---

### Step 4: Temporal Linking — Option B (Integer Linear Programming Solver)

```
[Candidate Edges (t -> t+1, t+2)]
               │
               ▼
[Log-Odds Weights: w = ln(p / (1-p))] ──► [ILP Solver (CBC / HiGHS / SCIP)] ──► [Lineage Graph]
                                                    ▲
[Biological Constraints & Division Penalty C_div] ──┘

```

1. **Candidate Edge Construction:**
* Build candidate directed edges between frame $t \to t+1$ (and optionally $t \to t+2$) for all cell pairs within $d_{\text{max}} \le 10.0\ \mu\text{m}$.


2. **Edge Weight Calculation:**
* Convert physical distances into connection probabilities via a Gaussian motion model:

$$p_{uv} = \exp\left(-\frac{d_{uv}^2}{2\sigma_d^2}\right)$$


* Convert probabilities to linear log-odds objective weights:

$$w_{uv} = \log\left(\frac{p_{uv}}{1 - p_{uv}}\right)$$




3. **Formulate ILP Optimization:**
* **Objective:**

$$\max \sum_{e \in \mathcal{E}} w_e x_e - \sum_{u \in \mathcal{V}} C_{\text{div}} y_u \quad (x_e \in \{0, 1\}, y_u \in \{0, 1\})$$


* **Hard Constraints:**
* Max 1 parent: $\sum_u x_{uv} \le 1, \quad \forall v$
* Max 2 daughters: $\sum_v x_{uv} \le 2, \quad \forall u$
* Mitosis indicator: $\sum_v x_{uv} = 1 + y_u, \quad \forall u$ (penalizes division unless both daughter edges outweigh $C_{\text{div}}$)




4. **Solve Globally:**
* Solve using an open-source MIP solver (`PuLP` with CBC/HiGHS or `scipy.optimize.milp`).



---

### Step 5: Graph Post-Processing & Topological Repair

1. **Gap Recovery (Bridge Detection Blinks):**
* For track endpoints at frame $t$ that have no child, and track starts at frame $t+2$ with no parent:
* If physical distance $d(t, t+2) \le 12.0\ \mu\text{m}$, interpolate a virtual node at frame $t+1$ and link $t \to t_{\text{interp}} \to t+2$.


2. **Isolated Node Pruning:**
* Filter out any false positive detections that have zero incoming and zero outgoing edges.



---

### Step 6: Step-by-Step Experimentation Roadmap

To systematically evaluate improvements and maintain alignment between Cross-Validation (CV) and Leaderboard (LB):

| Phase | Detection Method | Linking Method | Mitosis Handling | Key Purpose |
| --- | --- | --- | --- | --- |
| **Run 1** | Single-Scale DoG | Hungarian Matching | None ($1 \to 1$) | Establish the simplest, fast baseline. |
| **Run 2** | Multi-Scale DoG | Hungarian Matching | None ($1 \to 1$) | Measure gain from multi-scale blob detection. |
| **Run 3** | Multi-Scale DoG | Hungarian Matching | Heuristic (Pass 2) | Benchmark simple division matching against baseline. |
| **Run 4** | Multi-Scale DoG | ILP Optimization | Global Penalty ($C_{\text{div}}$) | Evaluate principled global optimization vs. heuristic matching. |
| **Run 5** | Multi-Scale DoG | ILP Optimization | Global Penalty + Gap Repair | Final rule-based candidate before introducing deep learning. |