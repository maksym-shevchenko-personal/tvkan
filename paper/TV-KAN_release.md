# Tensor Voting for Structure Discovery in Kolmogorov–Arnold Networks

Maksym Shevchenko · December 2026

## Abstract

Kolmogorov–Arnold networks are interpretable only when training ends in a small graph that mirrors the target function. We find that graph by tensor voting: each node carries an orientation tensor, each edge is gated by a voting field, and annealing turns a dense network into a sparse, oriented one. Frozen before testing, on 19 held-out Feynman formulas with 10 seeds, the method solves 184 of 190 runs against 163 for pykan at similar size. With an Occam step that merges hidden nodes it solves 186, and its seeds reach the same graph in 158 runs (pykan 76, BIMT 28).

## 1 Introduction

A KAN replaces the fixed activations of a multilayer perceptron with learnable univariate functions on edges, so a trained network can be read as a composition of one-dimensional functions ([Liu et al., 2024](https://arxiv.org/abs/2404.19756)). That reading is only possible when the network is small and its graph matches how the target function is actually composed. A KAN that fits the data with 20 redundant edges is accurate but tells us nothing.

The standard way to get a small graph is sparsity regularization followed by pruning: L1 and entropy penalties in pykan, a wiring-length cost in BIMT ([Liu et al., 2023](https://doi.org/10.3390/e26010041)). Both act edge by edge and leave the outcome sensitive to the random seed. We treat structure discovery as a perceptual grouping problem instead. Tensor voting ([Guy and Medioni, 1996](https://doi.org/10.1007/BF00144119)) infers coherent curves from noisy local evidence by letting tokens cast oriented votes on each other. Applied to the nodes of a KAN, it lets the network agree on which connections form a coherent flow from inputs to outputs, and suppresses the rest while training.

Contributions:

1. TV-KAN, a KAN in which each edge is gated by a tensor-voting field between its endpoints, with an annealing schedule from ball to stick votes and non-maximum suppression among hidden nodes.
2. A pipeline that makes the found graph usable: pruning by per-output attribution (invariant to output scale), baking the votes into the edge functions, and a two-phase spline grid.
3. An Occam step that deletes or merges hidden nodes, evaluated as a separate, method-agnostic tool on both TV-KAN and pykan.
4. A held-out protocol (method frozen with checksums before it saw the test formulas; validation-based choice of every method's sparsity weight), a 2×2 design (method × Occam step) and a voting-off ablation, which separate what voting, the rest of the pipeline and the Occam step each contribute.
5. A stress test on three noisy real data sets and synthetic structure tests with 8–10 inputs, with a diagnosis of where weak true inputs and weak terms are lost.

**Main results.** The method was frozen after development on 8 synthetic tasks (Appendix A) and tested on 19 two-variable Feynman formulas it had never seen, against pykan and a KAN version of BIMT. Every run is reported (10 seeds per formula, where Liu et al. report the best of several), and every trained model of every method is refined by grid extension (Section 4). Without the Occam step TV-KAN solves 184 of 190 runs against 163 for pykan (exact McNemar test, p = 10⁻⁴) at a similar median size (7 against 7.5 edges). The Occam step compresses both methods and lifts exact recovery of separable structure for both (TV-KAN 36 → 70 of 80 runs, pykan 18 → 70), but pykan with it solves only 159 runs against 186 for TV-KAN with it (p = 1.4×10⁻⁶). With it TV-KAN lands on the formula’s most common graph in 158 of 190 runs (pykan 76, BIMT 28); BIMT solves 188 runs with networks about three times larger. Switching voting off shows that voting itself compresses the graph from 19 to 7 edges without losing success, and that under the Occam step it keeps more compact graphs correct (169 against 156 of 190 runs, p = 0.015; Section 8). The limits are products between inputs and weak inputs. On synthetic tasks with 8–10 inputs TV-KAN recovers additive modules in every seed but not sums of pairwise products (Appendix E); on three noisy real data sets it keeps the main dependencies in smaller networks but drops weak true inputs and is less accurate, which on transits traces to the fixed attribution pruning threshold (Appendix C).

## 2 Related work

**KAN and its pruning.** KANs place B-spline activations on edges ([Liu et al., 2024](https://arxiv.org/abs/2404.19756)); pykan trains them with L1 and entropy penalties on edge activations, prunes nodes and edges below an attribution threshold, and can snap edges to symbolic functions. KAN 2.0 adds attribution scores used for pruning ([Liu et al., 2024b](https://arxiv.org/abs/2408.10205)). Liu's thesis reports the smallest pruned KAN shapes for dimensionless Feynman formulas (Table 2.10), which we use as a reference.

**Learned sparse KAN architectures.** Recent work makes the structure of a KAN a training target in its own right. Bagrow and Bongard ([2025](https://arxiv.org/abs/2512.12448)) gate every edge with a differentiable ℓ₀ relaxation and add DenseNet-style forward connections and learnable exit gates at every layer, all trained under a minimum-description-length objective that counts open gates. In a 2×2×2 design on symbolic, dynamical-system and real-world tasks, edge gates alone remove edges but not depth and typically harm accuracy; together with forward connections or exits, which select the depth, they give compact, accurate networks. The authors note that these mechanisms can be sensitive to initialization and to the seed. ShapKAN ([Fan et al., 2025](https://arxiv.org/abs/2510.01663)) scores nodes by Shapley values, which unlike pykan’s attribution scores do not change when the input range is shifted, and prunes on those scores. Both methods judge each edge or node by its own score. In TV-KAN the nodes instead agree on shared orientations, and our evaluation centers on whether the graph found is the same across seeds and matches a reference topology.

**Robustness of KAN interpretations.** Sovrano et al. ([2026](https://arxiv.org/abs/2603.15250)) vary the seed, width, sparsity weight and pruning schedule of KANs on 10 Feynman tasks from SRBench, with 3 seeds. They find that extracting a symbolic operator for each edge independently is highly sensitive to these choices, and that choosing operators in the context of the whole network (each candidate swapped in and the network briefly refitted) gives the lowest median test error across the sweeps on 7 of the 10 tasks, often with a narrower spread. They measure robustness by test error only and leave measures of structural agreement across runs to future work. The seed matters for a KAN's accuracy too: on aerodynamic prediction, Jaraiz et al. ([2026](https://arxiv.org/abs/2606.27126)) find over several hundred seeds that a KAN's validation error varies far more with the seed than an MLP's, with some seeds giving very large errors. Section 7 of this paper measures exactly that for the graph: how often 10 seeds land on the same graph.

**Modularity by wiring cost.** BIMT embeds neurons in a geometric space and penalizes connection length, with neuron swaps, to obtain modular networks ([Liu, Gan and Tegmark, 2023](https://doi.org/10.3390/e26010041)). It was introduced for MLPs; we use a KAN version (wiring cost and repulsion on the same latent positions as TV-KAN, no voting) as a baseline.

**Tensor voting.** Tensor voting infers salient curves and surfaces from sparse, noisy tokens by propagating second-order orientation tensors through ball and stick voting fields ([Guy and Medioni, 1996](https://doi.org/10.1007/BF00144119); Medioni, Lee and Tang, 2000). To our knowledge it has not been used to learn the structure of a neural network.

**Symbolic regression.** AI Feynman ([Udrescu and Tegmark, 2020](https://doi.org/10.1126/sciadv.aay2631)) and PySR ([Cranmer, 2023](https://arxiv.org/abs/2305.01582)) recover closed-form formulas directly and solve many Feynman equations exactly. We do not compete with them: our object is the graph of a KAN, which is useful where a network is the model and interpretability is a by-product.

## 3 Method

### 3.1 Edges gated by a voting field

Every node *n* (inputs, hidden, outputs) is a token in a 2-D latent plane: its depth is its layer index, its height *yₙ* is learned, and nodes of one layer repel each other so that heights cannot collapse. Each node carries a spin-2 orientation tensor *zₙ* with |*zₙ*| ≤ 1: |*zₙ*| is the stick strength (a directed flow), 1 − |*zₙ*| the ball part (connect in any direction), and arg(*zₙ*)/2 the flow direction *uₙ*. The edge from node *i* to node *j* in the next layer computes

```latex
\phi_{ij}(x) = g_{ij}\,\big(\mathrm{spline}_{ij}(x) + w_{ij}\,\mathrm{silu}(x)\big),\qquad g_{ij} = e^{-s_{ij}^2/\sigma^2}\, a_i(\hat d)\, a_j(\hat d)\, \gamma_i\, \gamma_j
```

where *sᵢⱼ* is the length of the edge in the latent plane and *d̂* its direction. Each factor *aₙ* is the classical ball/stick voting field of node *n*, and the product *aᵢ aⱼ* is symmetric in sender and receiver:

```latex
a_n(\hat d) = \big(1 - |z_n|\big) + |z_n|\,\big(\hat d \cdot u_n\big)^{2m}
```

The first term is the ball (it accepts any direction), the second the stick (it accepts directions close to *uₙ*, more sharply as *m* grows). The splines are cubic B-splines with 5 intervals during training (Section 5 also refines trained models to 10, 20 and 50 intervals). Voting sets the structure; splines set the shape.

### 3.2 Tensor accumulation, annealing and suppression

Every 5 optimization steps each node's tensor is updated as the saliency-weighted mean of the spin-2 directions of its incoming and outgoing edges (an exponential moving average, rate 0.2). Coherent useful edges make a node a stick; edges in all directions make it a ball. Over training the field is annealed: the width *σ* shrinks from 3 to 1 (layers are 1 apart), the stick sharpness *m* grows from 0 to 3, and from 20% of training a non-maximum suppression factor *γₙ* fades hidden nodes that are dominated by a nearby node of the same layer:

```latex
\gamma_n = \left(\frac{S_n}{\max_{k \in \mathcal{N}(n)} S_k}\right)^{q}
```

where *Sₙ* is the saliency of node *n*, 𝒩(*n*) are the nodes of the same layer near *n*, and the exponent *q* rises to 4. The result is that a dense, ball-like network turns into a sparse, oriented one while it fits the data. The loss is the mean squared error plus an L1 penalty *λ* on spline and base coefficients (*λ* = 10⁻³ by default) and the repulsion term. Optimization is PyTorch L-BFGS with a strong-Wolfe line search: 200 outer steps of up to 20 inner iterations each (about 4000 iterations), history size 10. Annealing and tensor updates change the objective between outer steps while L-BFGS keeps its curvature history; Appendix D checks that this does not drive the result (history reset after each tensor update, and Adam with the same schedule).

### 3.3 Making the found graph usable

1. **Attribution pruning.** Each output gets importance 1; going backwards, a node's importance is split over its incoming edges in proportion to the spread of their functions over the data. An edge survives if its share for any output is at least 3%. This makes pruning invariant to the scale of the outputs; the tensors themselves are weighted by raw edge saliency, because attribution weights would break the fan-out of a feature shared by several outputs.
2. **Baking.** The votes are multiplied into the edge functions and voting is switched off, so the frozen graph is just a mask. Without this, an edge re-enabled later sits under a near-zero vote and cannot learn.
3. **Two-phase grid.** Structure search uses splines on tanh(x); the surviving edges are then projected by least squares onto splines over the actual data range and refitted for 100 steps.

### 3.4 The Occam step (separate from the method)

The Occam step is a post-training simplification that applies to any KAN; we evaluate it on TV-KAN and on pykan alike and report every result with and without it. Hidden nodes are visited from least to most important. Each is either deleted or merged into its most correlated neighbor that shares an input or an output with it (the survivor inherits the union of both nodes' edges). The change is kept if, after 60 refit steps, the scale-normalized training error stays within max(1.5× its previous value, previous + 0.03). A final refit of 100 steps follows. Baking matters mainly here: a merge re-enables edges, which would otherwise sit under near-zero votes and could not learn; without the Occam step baking only turns voting off for the final refit.

## 4 Experimental protocol

The method was developed on one set of tasks and evaluated, unchanged, on another.

- **Development set (8 tasks).** Five synthetic regression tasks (exp(sin πx₀ + x₁²), two sums, a function with distractor inputs, a sparse task with 10 inputs, a Gaussian times cosine) and the three symbolic tasks of the BIMT paper (independence, feature sharing, compositionality). All design choices in Section 3 were made while looking at results on these tasks (Appendix A).
- **Freeze.** The code and configuration were then frozen and recorded with SHA-256 checksums. Only the evaluation harness changed afterwards (input ranges, the λ grid, the validation output); the method file is byte-identical across every run reported here.
- **Held-out set.** The 19 two-variable dimensionless formulas of Liu's Table 2.10 (Appendix B). Inputs are drawn uniformly from fixed ranges and linearly rescaled to \[−1, 1\] for all methods; targets are noiseless. Train, validation and test sets have 2000 points each and are identical across seeds and methods.
- **Baselines.** pykan 0.2.8 (L-BFGS, 200 steps, L1 + entropy, prune at edge threshold 0.05, 100 refit steps) and BIMT-KAN (our KAN with the same latent positions, wiring-length cost and repulsion instead of voting). All three use the same network \[2, 20, 10, 1\], grid 5, cubic splines.
- **Sparsity weight.** Each method's default sparsity weight is multiplied by 0.3, 1 or 3. For each method and formula the multiplier with the lowest median validation error over seeds at 5 grid intervals is selected (ties go to the smaller multiplier); the test set is never used for selection.
- **Seeds and variants.** TV-KAN, pykan and BIMT: 10 seeds per formula and multiplier (1710 runs). The two variants of the 2×2, TV-KAN without the Occam step and pykan with it, under the same protocol, also with 10 seeds (1140 runs). The seed changes only the initial weights. All runs reported here, Feynman and real data, ran on one machine type (Google Cloud t2d-standard-8, AMD EPYC 7B13, 8 parallel single-threaded runs; the package versions are stored with the results). On it the results are reproducible bit for bit; the one exception, 13 grid-extension refinements, is given under Grid extension. An earlier computation of the same runs on four machines is compared in Section 7.
- **Metrics.** A run *solves* a formula when its absolute test RMSE is below 10⁻², the criterion of Liu's Table 2.10. Network size is the number of active edges. A run recovers the *exact structure* of a separable formula F(φ(a) + ψ(b)) when its graph is \[2, 1, 1, 1\] with 4 edges.
- **Grid extension (Section 5, Table 3).** After training, every saved model of every method is refined from 5 to 10, 20 and 50 spline intervals, with 100 refit steps without the sparsity penalty at each level; the level with the lowest validation error is chosen per run. TV-KAN and BIMT-KAN project their splines onto the finer grid by least squares (BIMT-KAN is first moved to the data-range grid only if this changes its validation error at 5 intervals by at most 1%; that held in 3 of its 190 selected runs, and the others stay on the tanh grid); pykan uses its own refine(). Refinement keeps the graph. Thirteen refinements were recomputed after two harness corrections, in a 2-core cloud container instead of the machine type above: the 10 pykan + Occam runs on I.16.6, first refined at a sparsity weight that the tie rule does not select, and those 3 BIMT-KAN runs, whose grid switch had first been decided on test error. Tables 1, 3 and 5 report results after grid extension; Table 2 reports the same runs at 5 intervals.

## 5 Results on the held-out Feynman set

The TV-KAN pipeline makes training reliable and the Occam step makes the graph small, for either method (Table 1: 10 seeds, after grid extension). Without the Occam step TV-KAN solves 184 of 190 runs and pykan 163, at a similar median size (7 and 7.5 edges); with it both shrink, but pykan + Occam solves 159 runs against 186 for TV-KAN. BIMT solves the most runs (188) with networks about three times larger. Table 2 gives the same runs at 5 grid intervals, before grid extension; the ranking is the same (TV-KAN 171, without the Occam step 175, pykan 152, pykan + Occam 148, BIMT 183). What voting itself contributes is isolated in Section 8.

**Table 1.** Voting × Occam step after grid extension: 19 formulas × 10 seeds, sparsity weight chosen on validation for each variant (at 5 intervals), grid level chosen per run on validation. Median edges and median RMSE: median over formulas of each formula's median over its 10 runs. Exact structure: runs on the 8 separable formulas that found the graph \[2, 1, 1, 1\] with 4 edges and RMSE < 10⁻².

| Variant | Formulas solved | Runs solved | Median edges | Median abs. test RMSE | Not larger than Liu's minimal shape | Exact structure | Formulas where all seeds agree on solved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TV-KAN (voting + Occam) | 19/19 | 186/190 | 6 | 2.1×10⁻⁴ | 18 | 70/80 | 15/19 |
| TV-KAN without Occam | 19/19 | 184/190 | 7 | 2.1×10⁻⁴ | 17 | 36/80 | 14/19 |
| pykan | 19/19 | 163/190 | 7.5 | 2.2×10⁻⁴ | 13 | 18/80 | 5/19 |
| pykan + Occam | 19/19 | 159/190 | 4 | 4.3×10⁻⁴ | 19 | 70/80 | 7/19 |
| BIMT-KAN | 19/19 | 188/190 | 19.5 | 8.5×10⁻⁵ | 3 | 5/80 | 17/19 |

Paired by formula and seed (exact McNemar test on solved/unsolved): TV-KAN without Occam vs pykan 25 : 4 (p = 1.0×10⁻⁴); TV-KAN vs pykan + Occam 30 : 3 (p = 1.4×10⁻⁶); TV-KAN without Occam vs pykan + Occam 29 : 4 (p = 1.1×10⁻⁵); TV-KAN vs pykan 25 : 2 (p = 5.6×10⁻⁶); TV-KAN vs BIMT 2 : 4 (p = 0.69). The Occam step changes success for neither method (TV-KAN with vs without 3 : 1, p = 0.63; pykan with vs without 12 : 16, p = 0.57). Smallest network among the five variants (ties count for each): pykan + Occam on 18 formulas, TV-KAN on 12, TV-KAN without Occam on 10, pykan on 6, BIMT on 2. Runs of one formula share its difficulty, so these pairs are not independent. A sign test over formulas, on the number of seeds solved, points the same way: TV-KAN against pykan 14 : 2 with 3 ties (exact two-sided p = 0.004), TV-KAN without Occam against pykan 13 : 1 with 5 ties (p = 0.002), TV-KAN against pykan + Occam 11 : 1 with 7 ties (p = 0.006), TV-KAN against BIMT 1 : 3 with 15 ties (p = 0.63).

**Table 2.** The same five variants and runs at 5 grid intervals, before grid extension (19 formulas × 10 seeds); columns as in Table 1.

| Variant | Formulas solved | Runs solved | Median edges | Median abs. test RMSE | Not larger than Liu's minimal shape | Exact structure | Formulas where all seeds agree on solved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TV-KAN (voting + Occam) | 18/19 | 171/190 | 6 | 1.2×10⁻³ | 17 | 69/80 | 14/19 |
| TV-KAN without Occam | 18/19 | 175/190 | 7 | 9.8×10⁻⁴ | 16 | 36/80 | 16/19 |
| pykan | 19/19 | 152/190 | 7.5 | 8.6×10⁻⁴ | 12 | 19/80 | 5/19 |
| pykan + Occam | 18/19 | 148/190 | 4 | 1.4×10⁻³ | 18 | 70/80 | 8/19 |
| BIMT-KAN | 19/19 | 183/190 | 19.5 | 1.1×10⁻³ | 3 | 5/80 | 17/19 |

At 5 intervals TV-KAN solves more runs than pykan (27 : 8, p = 0.002) and fewer than BIMT (1 : 13, p = 0.002); TV-KAN without the Occam step against pykan 28 : 5 (p = 6.6×10⁻⁵). Grid extension adds 15 solved runs for TV-KAN, 9 for TV-KAN without the Occam step, 11 for pykan, 11 for pykan + Occam and 5 for BIMT; graphs and edge counts do not change.

Liu's shapes are the smallest pruned KANs reaching RMSE < 10⁻² over 3 seeds and several depths with grids up to 200 intervals; we count them as fully connected (an upper bound) and collapse a final single-node layer of our depth-3 networks, since a composition of univariate maps is univariate. Ten runs crashed inside pykan and count as unsolved, the same five for pykan and for pykan + Occam: four at the largest weight (×3), where pruning removed a whole layer (I.27.6 seeds 0 and 5, II.35.18 seeds 5 and 9), and one internal error at ×1 (I.30.3, seed 9). None was at a selected weight. No TV-KAN or BIMT run failed.

**Table 3.** TV-KAN finds smaller networks than pykan, consistently across seeds, solves more runs and is comparably accurate. Per formula, 10 seeds each, for each method: runs solved (out of 10); edges of the solving runs, written as median (smallest): the median edge count over the runs that solve the formula, and in parentheses the smallest solving network, the statistic Liu et al. report; and the median absolute test RMSE over all 10 runs. Liu et al. report the best run per formula; here every run is counted. Results are after grid extension (Section 4): each run is refined from 5 to 10, 20 and 50 grid intervals and the grid with the lowest validation error is reported; λ is the one selected by median validation error. Refinement keeps the graph, so edge counts are those of the trained network. Bold marks the better of TV-KAN and pykan in each quantity; equal values are not marked. The last row pools all 190 runs per method. By the median, TV-KAN's networks are smaller than pykan's on 17 formulas and larger on none; of the 161 formula–seed pairs that both methods solve, TV-KAN's network is smaller in 126 and larger in 1. BIMT-KAN has the lowest error on 14 of 19 formulas, but its networks are two to three times larger (median 18 edges, against 6 for TV-KAN and 8 for pykan): its better fit comes with graphs far from the formula's minimal one (exact structure in 5 of 80 runs, Table 1). In the last row, edges are the median over all solving runs and RMSE the median over all runs; Table 1 instead takes the median over formulas.

| Formula | f(a, b) | Liu min. | TV-KAN solved | TV-KAN edges, median (smallest) | TV-KAN RMSE | pykan solved | pykan edges, median (smallest) | pykan RMSE | BIMT-KAN solved | BIMT-KAN edges, median (smallest) | BIMT-KAN RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| I.6.2 | exp(−a²/2b²)/√(2πb²) | \[2,2,1\] | **10** | **6 (6)** | 1.6×10⁻⁴ | 7 | 11 (6) | 1.6×10⁻⁴ | 9 | 15 (9) | 7.6×10⁻⁵ |
| I.12.11 | 1 + a sin b | \[2,2,1\] | **10** | **7 (7)** | **1.8×10⁻⁴** | 9 | 9 (7) | 2.2×10⁻⁴ | 10 | 19.5 (12) | 1.1×10⁻⁴ |
| I.13.12 | a(1/b − 1) | \[2,2,1\] | 9 | **7 (7)** | 2.1×10⁻⁴ | **10** | 11.5 (9) | **1.4×10⁻⁴** | 10 | 19.5 (13) | 6.7×10⁻⁵ |
| I.15.3x | (1 − a)/√(1 − b²) | \[2,1,1\] | **10** | 4 (4) | **1.9×10⁻³** | 9 | 4 (4) | 2.1×10⁻³ | 10 | 21.5 (16) | 1.1×10⁻³ |
| I.16.6 | (a + b)/(1 + ab) | \[2,2,1\] | **10** | 4 (4) | **1.3×10⁻⁵** | 9 | 4 (4) | 2.4×10⁻⁵ | 10 | 6 (4) | 1.9×10⁻⁵ |
| I.18.4 | (1 + ab)/(1 + a) | \[2,2,1\] | 9 | **4 (4)** | **2.8×10⁻⁴** | **10** | 5 (4) | 3.3×10⁻⁴ | 9 | 11 (6) | 9.2×10⁻⁵ |
| I.26.2 | arcsin(a sin b) | \[2,2,1\] | **10** | **7 (6)** | **8.6×10⁻⁴** | 8 | 16 (13) | 3.3×10⁻³ | 10 | 22 (16) | 5.3×10⁻⁴ |
| I.27.6 | 1/(1 + ab) | \[2,1,1\] | **10** | **4 (4)** | **3.1×10⁻⁶** | 9 | 7 (4) | 1.2×10⁻⁵ | 10 | 12.5 (6) | 4.3×10⁻⁵ |
| I.30.3 | sin²(ab/2)/sin²(b/2) | \[2,4,3,1\] | **9** | **10 (9)** | **7.3×10⁻³** | 7 | 22 (15) | 7.6×10⁻³ | 10 | 41 (30) | 5.2×10⁻⁴ |
| I.30.5 | arcsin(a/b) | \[2,1,1\] | **10** | **7 (6)** | **2.6×10⁻⁴** | 8 | 7.5 (6) | 2.6×10⁻³ | 10 | 17.5 (10) | 3.6×10⁻⁴ |
| I.37.4 | 1 + a + 2√a cos b | \[2,2,1\] | **9** | **6 (6)** | **2.7×10⁻⁴** | 7 | 9 (6) | 7.4×10⁻⁴ | 10 | 24 (14) | 1.5×10⁻⁴ |
| I.40.1 | a e⁻ᵇ | \[2,2,1\] | 10 | **4 (4)** | 2.5×10⁻⁴ | 10 | 6 (6) | **7.2×10⁻⁵** | 10 | 16 (11) | 7.0×10⁻⁵ |
| I.44.4 | a ln b | \[2,2,1\] | **10** | **7 (6)** | **7.6×10⁻⁵** | 9 | 10 (7) | 1.3×10⁻⁴ | 10 | 20.5 (10) | 5.2×10⁻⁵ |
| I.50.26 | cos a + b cos²a | \[2,3,1\] | **10** | **6.5 (6)** | **8.7×10⁻⁴** | 6 | 12.5 (8) | 6.0×10⁻³ | 10 | 22 (10) | 1.7×10⁻⁴ |
| II.2.42 | (a − 1)b | \[2,2,1\] | **10** | **7 (6)** | **9.7×10⁻⁵** | 8 | 8 (7) | 2.2×10⁻⁴ | 10 | 19.5 (10) | 8.5×10⁻⁵ |
| II.11.27 | ab/(1 − ab/3) | \[2,1,1\] | **10** | **4 (4)** | 8.3×10⁻⁴ | 9 | 7 (4) | **4.0×10⁻⁴** | 10 | 23.5 (16) | 1.3×10⁻⁴ |
| II.35.18 | a/(eᵇ + e⁻ᵇ) | \[2,1,1\] | **10** | **4 (4)** | 1.4×10⁻⁴ | 8 | 7 (6) | **2.6×10⁻⁵** | 10 | 11 (4) | 4.8×10⁻⁵ |
| II.38.3 | a/b | \[2,1,1\] | 10 | **4 (4)** | 2.1×10⁻⁴ | 10 | 6 (5) | **9.2×10⁻⁵** | 10 | 16.5 (13) | 5.9×10⁻⁵ |
| III.10.19 | √(1 + a² + b²) | \[2,1,1\] | 10 | **4 (4)** | **7.7×10⁻⁶** | 10 | 5 (5) | 1.4×10⁻⁵ | 10 | 13 (6) | 6.6×10⁻⁵ |
| **All 19** | – | – | **186/190** | **6** | **2.3×10⁻⁴** | 163/190 | 8 | 2.8×10⁻⁴ | 188/190 | 18 | 1.0×10⁻⁴ |

At 5 grid intervals TV-KAN's only unsolved formula is the N-slit interference I.30.3, which no method solves reliably there (Table 2); with grid extension TV-KAN solves it in 9 of 10 seeds (Table 3). On I.16.6 all three methods find the rapidity form tanh(atanh a + atanh b), a \[2,1,1,1\] graph smaller than Liu's reported \[2,2,1\]. On II.38.3 every network with the exact single-node graph \[2,1,1,1\] (TV-KAN with or without the Occam step, pykan + Occam, and one plain pykan run) stops at 5 intervals at an absolute error of 1.4–2.0×10⁻³ at every sparsity weight and seed: with one hidden node a/b must be written as exp(ln a − ln b), and ln a is singular at the edge a = 0 of its range, where a 5-interval spline cannot follow it (TV-KAN's error is three times larger for a < 0.2 than for a > 0.5). pykan's two-node networks avoid the logarithm and are more accurate at 5 intervals (median 6.2×10⁻⁴ at the selected weight, Table 2). Grid extension lowers both errors but keeps the order: TV-KAN's single-node networks reach 2.1×10⁻⁴ and pykan's two-node networks 9.2×10⁻⁵ (Table 3), so on II.38.3 the exact graph still costs accuracy at 50 intervals.

A grid check on these two formulas (one cloud machine, seeds 0–2 unless noted, absolute test RMSE) separates the limit of the 5-interval grid from the method. On II.38.3 a finer grid removes the plateau: TV-KAN keeps the exact \[2,1,1,1\] graph in all 9 runs, and its error falls from 1.4×10⁻³ at 5 intervals to 4.8–5.5×10⁻⁴ at 20 and 2.7–6.5×10⁻⁴ at 50. On I.30.3 TV-KAN trained from the start on a finer grid stays unsolved: 0.018–0.073 at 5 intervals and 0.014–0.062 at 20; at 50 intervals (seed 0) the fit before the Occam step is poor and the step collapses the network to 3 edges. pykan trained from the start on a finer grid does worse (0.12 at 20 intervals; at 50 its loss does not move in 200 steps). With Liu's grid extension instead (train at 5 intervals, then refine to 10, 20 and 50 with 100 refit steps after each), pykan solves I.30.3 in 4 of 5 seeds at 20 intervals (0.0020–0.0060; the fifth 0.038) and overfits at 50. pykan's success on I.30.3 in Liu et al. is consistent with grid extension, which we therefore apply to every saved model of every method (Tables 1 and 3).

## 6 Structure and symbolic recovery

Over 10 seeds, after grid extension, TV-KAN recovers the reference topology of the eight separable formulas in 70 of 80 runs, against 18 for pykan and 5 for BIMT; the 2×2 shows that this comes mostly from the Occam step, which lifts pykan just as far (70 of 80). TV-KAN recovers 3 formulas symbolically against 1 for pykan (one seed, at grid 5; see below).

**Exact structure.** The reference topology is F(φ(a) + ψ(b)), in our depth-3 network the graph \[2,1,1,1\] with 4 edges. It is scored on a chosen set of eight formulas: the seven to which Liu assigns the minimal shape \[2,1,1\] (I.15.3x, I.27.6, I.30.5, II.11.27, II.35.18, II.38.3, III.10.19) plus I.16.6 in its rapidity form. The set is not exhaustive. I.40.1 = a·exp(−b) can also be written exp(log a − b) for a > 0, with the same boundary singularity at a = 0 as II.38.3 = exp(log a − log b); we keep it out because Liu gives it \[2,2,1\]. Adding it changes no conclusion: TV-KAN finds the 4-edge graph on I.40.1 in all 10 seeds and pykan in none, and the counts below become 80/90 for TV-KAN, 18/90 for pykan and 5/90 for BIMT. I.18.4 = (1 + ab)/(1 + a) = 1 − (a/(1 + a))(1 − b) is also a product of one-variable factors, but its second factor reaches 0 at the edge b = 1 of its range, so its log-separable form is singular there; Liu gives it \[2,2,1\] too. Adding it instead gives 79/90 for TV-KAN, 23/90 for pykan and 5/90 for BIMT (TV-KAN without Occam 42/90, pykan + Occam 80/90); adding both gives 89/100, 23/100 and 5/100. No conclusion changes. At the selected sparsity weight and after grid extension, the share of runs that found exactly this graph with RMSE < 10⁻² is, over 10 seeds, 70/80 for TV-KAN, 18/80 for pykan and 5/80 for BIMT (Table 1). Without the Occam step it is 36/80 for TV-KAN and 18/80 for pykan, rising to 70/80 for both with it. The TV-KAN pipeline without the Occam step doubles it against pykan; the single-node graph is the Occam step's work, which merges the two or three hidden nodes that both methods otherwise leave.

The symbolic check below uses the rerun’s saved models of TV-KAN and pykan with their default post-processing (TV-KAN with the Occam step, plain pykan), seed 0, before grid extension; each model’s edge data are recomputed on the 2000 training points. On the earlier mixed-machine models the same check gave 5 against 2: TV-KAN then also recovered I.40.1 and III.10.19, and pykan I.27.6, which on the rerun’s models stay approximate (relative error 2.5×10⁻⁴, 9.4×10⁻³ and 1.9×10⁻³). With one seed the count moves with the last bits of the arithmetic; extending the check to all seeds and variants is open.

**Symbolic recovery.** For one seed per formula (sparsity weight ×1), the trained networks of TV-KAN and pykan were turned into closed forms by the same procedure. Chains of single-input nodes are first collapsed, so an outer function split over several layers becomes one edge. Each edge is fitted by c·g(a·u + b) + d for g in a fixed library (x, x², x³, 1/x, 1/x², √x, 1/√x, exp, log, sin, tanh, arctanh, arcsin, arctan, Gaussian), keeping the 3 best candidates per edge. The combination of candidates and all constants are then chosen jointly by refitting the closed form on the training data. A formula counts as recovered when the closed form reaches relative test RMSE < 10⁻⁴; a wrong form stays above about 10⁻³.

**Table 4.** Symbolic recovery, 19 formulas, seed 0, sparsity weight ×1.

| Method | Recovered | Approximate (< 10⁻²) | Not recovered |
| --- | --- | --- | --- |
| **TV-KAN** | **3** | 10 | 6 |
| pykan | 1 | 9 | 9 |

TV-KAN's recovered closed forms, constants rounded: tanh(atanh a + atanh b) for I.16.6; ½ − ½ tanh(½ ln 3.60a + ½ ln 3.59b − 1.279), which equals 1/(1 + 0.999ab), for I.27.6; and 1.0001·a/b for II.38.3. pykan recovers I.16.6. Formulas that need a product of two hidden nodes are recovered by neither method; where an input range reaches a singularity of the natural form (ln(1 − a) at a = 1 in I.15.3x) the spline cannot follow it and the closed form is wrong.

## 7 Robustness to the random seed

The graph TV-KAN finds is largely a property of the formula, not of the initialization: over 10 seeds the most common graph of a formula recurs in 158 of 190 runs (pykan 76, BIMT 28). Two runs count as the same graph when they have the same number of active nodes in every layer, the same number of active edges and the same inputs feeding the output; the comparison is therefore blind to a permutation of hidden nodes (and coarser than an exact graph isomorphism). Data are identical across seeds, so the spread below measures sensitivity to the initial weights alone.

**Table 5.** Seed dependence at the selected sparsity weight, five variants, 19 formulas × 10 seeds, after grid extension. Graphs and edge counts do not change with grid extension; which runs solve does.

| Variant | Formulas solved per seed | Mean edges of solving runs, per seed | Formulas where all 10 seeds agree on solved/unsolved | Runs sharing the most common exact graph | Edge-count range across seeds, median / max |
| --- | --- | --- | --- | --- | --- |
| TV-KAN (voting + Occam) | 17–19 | 5.3–5.9 | 15/19 | 158/190 | 1 / 7 |
| TV-KAN without Occam | 17–19 | 6.4–7.6 | 14/19 | 97/190 | 4 / 8 |
| pykan | 14–18 | 7.7–10.6 | 5/19 | 76/190 | 7 / 15 |
| pykan + Occam | 13–17 | 4.8–5.9 | 7/19 | 134/190 | 3 / 9 |
| BIMT-KAN | 18–19 | 17.6–20.4 | 17/19 | 28/190 | 16 / 31 |

*Chart: Across 10 seeds TV-KAN keeps its edge count; BIMT's varies by \~16 edges (Feynman held-out runs: 19 formulas × all 10 seeds per method at the selected sparsity weight; edges of the selected network, solved after grid extension; from the per-run result files. The three methods are shown; the two 2×2 variants are summarised in Table 5)*

**BIMT is reliable in accuracy but not in structure.** Its seeds agree on whether a formula is solved in 17 of 19 formulas, yet the most common graph of a formula recurs in only 28 of 190 runs, and a formula's edge count varies by 16 edges across seeds (median). This agrees with the seed sensitivity Liu reports for BIMT. TV-KAN shows the opposite pattern: the same graph in 158 of 190 runs and edge counts within 1 edge. pykan varies in both. TV-KAN's disagreements are confined to I.13.12, I.18.4, I.30.3 and I.37.4, each solved by 9 of 10 seeds.

**Voting or Occam?** The 2×2 separates the two kinds of reproducibility (Table 5). Agreement on *whether* a formula is solved comes from the TV-KAN pipeline: 14 of 19 formulas without the Occam step and 15 with it, against 5 for pykan and 7 for pykan + Occam. Landing on the *same graph* is helped by both: without the Occam step TV-KAN's most common graph recurs in 97 of 190 runs against pykan's 76; the Occam step lifts them to 158 and 134. It also narrows the spread of edge counts across seeds for both methods.

**Numerical perturbation.** Every run was repeated on a single machine type (Section 4). The 715 runs that had first been computed on that machine type reproduced bit for bit; runs first computed elsewhere differed in the last bits of floating-point arithmetic (another CPU and torch build), which training amplifies like a weak extra seed. The share of such runs whose final graph changed was 21% for TV-KAN (87 of 416, first run on the i7), 53% for pykan (222 of 419) and 80% for BIMT (335 of 420); in the 2×2 variants (first run on a laptop and a 2-core container) it was 58% for TV-KAN without the Occam step (90 of 156) and 24% for pykan + Occam (36 of 151). As across seeds, a stable final graph comes mostly from the Occam step; the machine pairs differ between rows, so these shares are indicative only.

## 8 Ablation: switching voting off

The 2×2 of Section 5 compares whole pipelines. To see what tensor voting itself adds, the ablation switches it off (all votes fixed to 1, everything else unchanged) and crosses it with the Occam step, at sparsity weight ×1 and 5 grid intervals, on the 19 formulas × 10 seeds of the rerun, so every variant is compared on the same 190 (formula, seed) pairs. The two voting-off variants ran on a second VM of the same machine type with the same package versions. Its result: voting compresses the graph during training, from 19 to 7 edges, without losing success (176 against 167 runs solved, p = 0.06), and under the Occam step it keeps more compact graphs correct (169 against 156, p = 0.015); on the 8-input modules task, under the full protocol, voting is needed for success too (Appendix E). An earlier 3-seed version on mixed machines gave the same picture, except that under the Occam step its 5 : 1 pairs were not significant.

**Table 6.** Voting-off ablation, 190 paired runs (19 formulas × 10 seeds), sparsity weight ×1, 5 grid intervals; a crashed run (one each for the two pykan rows) counts as not solved. Training time per run on t2d-standard-8, 8 runs in parallel.

| Variant | Runs solved | Median abs. RMSE | Mean edges | Training (s) |
| --- | --- | --- | --- | --- |
| Voting + Occam (TV-KAN) | 169 | 1.4×10⁻³ | 5.6 | 488 |
| Voting, no Occam | 176 | 1.1×10⁻³ | 7.1 | 292 |
| No voting, Occam | 156 | 1.8×10⁻³ | 5.2 | 607 |
| No voting, no Occam | 167 | 4.7×10⁻⁴ | 19.0 | 238 |
| pykan | 150 | 2.0×10⁻³ | 9.3 | 310 |
| pykan + our Occam step | 147 | 2.1×10⁻³ | 5.4 | 416 |

- **Voting compresses.** Without the Occam step, voting reduces the graph from 19.0 to 7.1 edges; it is smaller in 176 of 190 pairs and larger in 13, and solves slightly more runs (176 vs 167; 14 : 5 discordant pairs, p = 0.06). The median error is about twice as high (1.1×10⁻³ against 4.7×10⁻⁴).
- **The Occam step equalizes size.** With it, all variants end between 5.2 and 5.6 edges, pykan included. Compactness alone therefore does not separate the methods; what separates them is how often the compact graph is still correct.
- **Voting keeps the compact graph correct.** With the Occam step, voting adds 19 successes to 6 (169 vs 156; exact McNemar test, p = 0.015; formula-level sign test 6 : 1, p = 0.13). The Occam step costs 11 runs without voting (167 → 156, 0 : 11 pairs, p = 0.001) and 7 with it (176 → 169, 0 : 7, p = 0.016). The rest of the pipeline (attribution pruning, baking, two-phase grid) adds reliability of its own: without voting or Occam it solves 167 of 190 against pykan's 150 (27 : 10, p = 0.008), but with 19-edge graphs; with the Occam step and no voting it is not clearly better than pykan + Occam (156 vs 147, 25 : 16, p = 0.21).
- **The full method versus pykan** with the same Occam step: 169 vs 147 solved, discordant pairs 25 to 3 (p = 3×10⁻⁵).

The variant with voting and no Occam step dominates pykan on all three axes at once: more runs solved (176 vs 150), fewer edges (7.1 vs 9.3) and no more training time (292 s vs 310 s).

## 9 Cost: training versus inference

TV-KAN with the Occam step takes 1.6× the training time of plain pykan (513 s vs 321 s) and 1.3× that of pykan with the same Occam step (391 s); without the Occam step on either side, 0.9× (275 s vs 321 s). The Occam step costs about 240 s per run for TV-KAN and 70 s for pykan, so it is the main training overhead of the full method. Times are per run on the one machine type used throughout (8 parallel single-threaded runs), over seeds 0–4 and all three sparsity weights: averaged first within each formula, then over the 19 formulas (284–285 runs per variant). Inference cost is counted as active edges, each a univariate function evaluation of about 50 floating-point operations (cubic B-spline with 4 nonzero bases, SiLU, weighted sum). The unpruned \[2, 20, 10, 1\] network has 250 edges.

**Table 7.** Cost per variant. Training on one machine; edges at the selected sparsity weight (Table 1).

| Variant | Training per run (s) | Training with the 3-value weight grid (s) | Median edges | Inference (\~FLOP) | Compression vs. dense |
| --- | --- | --- | --- | --- | --- |
| TV-KAN (voting + Occam) | 513 | \~1540 | 6 | \~300 | 42× |
| TV-KAN without Occam | 275 | \~830 | 7 | \~350 | 36× |
| pykan | 321 | \~960 | 7.5 | \~375 | 33× |
| pykan + Occam | 391 | \~1170 | 4 | \~200 | 63× |
| BIMT-KAN | 346 | \~1040 | 19.5 | \~975 | 13× |

TV-KAN without the Occam step trains a little faster than pykan and gives a network of about the same median size that is correct more often (Table 1). pykan + Occam gives the smallest networks but solves the fewest runs. The ratios agree with the earlier mixed-machine computation (TV-KAN 1.7× pykan's time on the Intel i7-7700) and with the voting-off ablation (Table 6, sparsity weight ×1), where the Occam step adds about two thirds to TV-KAN's time (488 s against 292 s). Inference cost here is that of the compact exported graph; both implementations as written still evaluate masked edges.

## 10 Limitations

- **Small problems.** All held-out formulas have two inputs. On synthetic tasks with 8–10 inputs (Appendix E) TV-KAN finds additive modules exactly but cuts the weakest parts of a function: a weak cross-module link (found in 2 of 10 seeds against 8) and the per-output terms of a shared feature, whose shared part it does find. Sums of pairwise products fail outright: on a ring of eight products TV-KAN ranks only 3 of the 8 true pairs among the strongest, against 8 for pykan and BIMT (medians over seeds; relative error 0.94 against 0.033 for pykan). This is the main limitation of v3. The multi-variable Feynman formulas are the next test.
- **What voting itself adds.** The 2×2 compares whole pipelines. Only the voting-off ablation isolates voting, with 10 seeds but at one sparsity weight and without grid extension; it attributes the compression and, under the Occam step, part of the reliability to voting, and the rest of the reliability to attribution pruning, baking and the two-phase grid. On the Feynman set a voting-off variant with validation-chosen weight and grid extension has not been run; on the 8–10-input tasks it has (Appendix E): voting tends to help on modules (10 against 5 of 10 seeds) and to hurt on the shared feature (2 against 7), neither difference significant at 10 seeds.
- **Accuracy at a smaller size.** TV-KAN reaches pykan's accuracy with smaller networks. After grid extension its median error over all 190 runs is 2.3×10⁻⁴ against pykan's 2.8×10⁻⁴ (lower on 13 of 19 formulas, higher on 6), while its solving networks have a median of 6 edges against pykan's 8 (Table 3); it also solves more runs (186 against 163; exact McNemar test on paired runs, p = 5.6×10⁻⁶). BIMT-KAN reaches a lower error (1.0×10⁻⁴; 188 runs solved, p = 0.69 against TV-KAN) with networks of median 18 edges, two to three times larger, far from the formula's minimal graph (exact structure in 5 of 80 runs, Table 1). At 5 grid intervals, before grid extension, the errors are close: 9.8×10⁻⁴ for TV-KAN without the Occam step against 8.6×10⁻⁴ for pykan (Table 2); the Occam step raises them to 1.2×10⁻³ and 1.4×10⁻³, because it keeps a change while the scale-normalized training error stays within max(1.5× its previous value, previous + 0.03), trading accuracy for a simpler graph.
- **Development set.** The method was tuned on 8 development tasks while looking at results; only the held-out set is free of this. Several hyperparameters (pruning threshold, Occam tolerance and factor, annealing schedule) were fixed by hand.
- **Baselines.** Each baseline used its default settings and the same 3-value weight grid; Liu's own results use per-formula tuning, deeper searches and grids up to 200 intervals, and report the best run; we report every run. Our BIMT-KAN is a simplified reimplementation, not Liu et al.’s code: it keeps the wiring-length cost (with repulsion) on a KAN, but has no neuron swapping, is pruned by a 5% layer-saliency rule rather than TV-KAN’s 3% per-output attribution and trains on the tanh input grid.
- **Grid size.** Every method trains with 5 spline intervals; Section 5 adds grid extension after training (to 50 intervals, applied to every method; Section 4 gives the details). Liu et al. grow grids to 200 intervals and report the best of several runs, so absolute errors are not directly comparable to theirs.
- **Ranges.** For 8 formulas the input ranges were chosen by us to avoid singularities (Appendix B); results near a singularity depend on them.
- **Statistics.** 10 seeds for all variants (Tables 1–3, 5 and 6), 1 for the symbolic check. In the ablation the voting effect without the Occam step (14 : 5, p = 0.06) is not significant, and the one under it (19 : 6, p = 0.015) is not significant in the formula-level sign test (6 : 1, p = 0.13). Runs of one formula are not independent; the formula-level sign test of Section 5 gives the same direction (p ≤ 0.006 against pykan and pykan + Occam).
- **Machines.** Every reported run comes from one machine type, on which the results reproduce bit for bit. On another CPU or torch build the last bits of floating-point arithmetic differ, and training amplifies this like a weak extra seed: in an earlier computation on four machines a fifth to four fifths of the final graphs differed, depending on the method (Section 7). Exact replication therefore needs the same machine type and package versions, which are stored with the results.
- **Noisy data.** On real data with noise and weak inputs (Appendix C) the frozen method drops weak true inputs and is less accurate than pykan. On transits the fixed 3% attribution threshold is the cause we found; on nuclei the fit is coarser than the weak term; on pulsars most losses came from z-scored inputs under tanh and disappear with the Feynman scaling (Appendix C, exploratory). A likely contributor: the data-range grid that TV-KAN switches to is symmetric about zero (x/r with r = 1.05·max|x| per input), so a skewed or heavy-tailed input leaves much of it unused. v3 is not yet suited to such data.
- **Symbolic recovery.** Our procedure is one reasonable choice of library and selection rule; formulas that need a product of two nodes were not recovered by either method.

## 11 Conclusion

Tensor voting gives a KAN a way to agree on its own structure while it trains. On held-out Feynman formulas, TV-KAN without any post-training simplification solves more runs than pykan at about the same network size, and its seeds agree on what they solve. The voting-off ablation shows that voting itself compresses the graph about 2.7× during training and, under the Occam step, keeps more compact graphs correct, while attribution pruning, baking and the two-phase grid add reliability of their own. The Occam step is a separate tool that compresses either method; after it TV-KAN still solves more runs than pykan and lands on the same graph across seeds more often. With the same grid extension for every method, TV-KAN solves 186 of 190 held-out runs, against 163 for pykan and 188 for BIMT with networks about three times larger. With 8–10 inputs it finds additive modules exactly but loses products between inputs and weak terms, the main limitation of v3. On noisy real data the frozen method keeps the main dependencies in small networks but loses weak true inputs. Next steps: a pruning rule decided on held-out data instead of a fixed attribution share, keeping v3's voting; the multi-variable Feynman formulas; the voting-off variant with validation-chosen weight and grid extension on the Feynman set; and a voting schedule that keeps weak terms.

## References

- Akeson, R. L., et al. (2013). The NASA Exoplanet Archive: data and tools for exoplanet research. *Publications of the Astronomical Society of the Pacific* 125, 989–999. [doi:10.1086/672273](https://doi.org/10.1086/672273)
- Bagrow, J., Bongard, J. (2025). Optimized architectures for Kolmogorov–Arnold networks. arXiv:2512.12448, v2 (2026). [arxiv.org/abs/2512.12448](https://arxiv.org/abs/2512.12448)
- Cranmer, M. (2023). Interpretable machine learning for science with PySR and SymbolicRegression.jl. arXiv:2305.01582. [arxiv.org/abs/2305.01582](https://arxiv.org/abs/2305.01582)
- Fan, W., Wang, C., Li, S., Liu, N. (2025). Shift-invariant attribute scoring for Kolmogorov–Arnold networks via Shapley value. arXiv:2510.01663. [arxiv.org/abs/2510.01663](https://arxiv.org/abs/2510.01663)
- Guy, G., Medioni, G. (1996). Inferring global perceptual contours from local features. *International Journal of Computer Vision* 20, 113–133. [doi:10.1007/BF00144119](https://doi.org/10.1007/BF00144119)
- Jaraiz, M., Gutierrez, F., Yeste, P., Sánchez-Domínguez, M., Valero, E., Rubio, G., Lacasa, L. (2026). Kolmogorov Arnold networks (KAN) for aerodynamic prediction: a comparison with MLPs and GNNs. arXiv:2606.27126. [arxiv.org/abs/2606.27126](https://arxiv.org/abs/2606.27126)
- Liu, Z. (2025). Enlightening artificial intelligence with science. PhD thesis, Department of Physics, Massachusetts Institute of Technology. [hdl.handle.net/1721.1/164490](https://hdl.handle.net/1721.1/164490)
- Liu, Z., Gan, E., Tegmark, M. (2023). Seeing is believing: brain-inspired modular training for mechanistic interpretability. *Entropy* 26(1), 41. [doi:10.3390/e26010041](https://doi.org/10.3390/e26010041)
- Liu, Z., Ma, P., Wang, Y., Matusik, W., Tegmark, M. (2024b). KAN 2.0: Kolmogorov–Arnold networks meet science. arXiv:2408.10205. [arxiv.org/abs/2408.10205](https://arxiv.org/abs/2408.10205)
- Liu, Z., Wang, Y., Vaidya, S., Ruehle, F., Halverson, J., Soljačić, M., Hou, T. Y., Tegmark, M. (2024). KAN: Kolmogorov–Arnold networks. arXiv:2404.19756. [arxiv.org/abs/2404.19756](https://arxiv.org/abs/2404.19756)
- Manchester, R. N., Hobbs, G. B., Teoh, A., Hobbs, M. (2005). The Australia Telescope National Facility pulsar catalogue. *Astronomical Journal* 129, 1993–2006. [doi:10.1086/428488](https://doi.org/10.1086/428488)
- Medioni, G., Lee, M.-S., Tang, C.-K. (2000). *A Computational Framework for Segmentation and Grouping.* Elsevier.
- Sovrano, F., Losavio, L., Vilone, G., Langheinrich, M. (2026). In-context symbolic regression for robustness-improved Kolmogorov–Arnold networks. arXiv:2603.15250; accepted at XAI 2026. [arxiv.org/abs/2603.15250](https://arxiv.org/abs/2603.15250)
- Udrescu, S.-M., Tegmark, M. (2020). AI Feynman: a physics-inspired method for symbolic regression. *Science Advances* 6(16), eaay2631. [doi:10.1126/sciadv.aay2631](https://doi.org/10.1126/sciadv.aay2631)
- Wang, M., Huang, W. J., Kondev, F. G., Audi, G., Naimi, S. (2021). The AME 2020 atomic mass evaluation (II). Tables, graphs and references. *Chinese Physics C* 45, 030003. [doi:10.1088/1674-1137/abddaf](https://doi.org/10.1088/1674-1137/abddaf)

## Appendix A: Development set

These 8 tasks shaped the method, so the numbers are optimistic for TV-KAN and are not evidence of generalization. Each design change addressed a failure seen here: pruning that depended on output scale (independence task), attribution-weighted tensors that broke a shared feature's fan-out (feature sharing), near-zero votes that blocked merged edges from learning, and redundant hidden nodes that only a delete-or-merge step removed.

**Table A1.** Development tasks, 5 seeds, default sparsity weights. For each method: solved = runs with the exact node count and correct inputs at relative RMSE < 5%; edges = median edges; rel. RMSE = median relative RMSE.

| Task | TV-KAN (frozen) solved | TV-KAN (frozen) edges | TV-KAN (frozen) rel. RMSE | pykan solved | pykan edges | pykan rel. RMSE | BIMT-KAN solved | BIMT-KAN edges | BIMT-KAN rel. RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| exp(sin πx₀ + x₁²) | 5 | 3 | 0.8% | 3 | 3 | 0.5% | 0 | 6 | 0.4% |
| two sums | 4 | 7 | 0.8% | 1 | 13 | 2.9% | 0 | 19 | 1.6% |
| distractor inputs | 5 | 7 | 0.4% | 0 | 8 | 0.1% | 0 | 10 | 0.6% |
| sparse, 10 inputs | 0\* | 8 | 0.9% | 5 | 11 | 0.3% | 3 | 11 | 1.3% |
| Gaussian × cosine | 5 | 8 | 0.2% | 1 | 6 | 5.9% | 3 | 8 | 0.8% |
| BIMT independence | 3 | 6 | 0.7% | 2 | 7 | 0.1% | 0 | 18 | 0.6% |
| BIMT feature sharing | 5 | 9 | 0.1% | 5 | 9 | 0.02% | 1 | 15 | 0.7% |
| BIMT compositionality | 5 | 7 | 1.5% | 0 | 14 | 64% | 0 | 13 | 1.1% |

\* On the sparse task TV-KAN found 2 hidden nodes in all seeds instead of the assumed 3: a valid and smaller representation, in which the additive terms share the product's nodes.

## Appendix B: Input ranges of the held-out formulas

Ranges follow the original formula's ranges in pykan's Feynman module where the dimensionless variable maps directly; otherwise (marked \*) we chose them before any run to avoid singularities.

| Formula | a | b |
| --- | --- | --- |
| I.6.2 | \[−1, 1\] | \[0.5, 2\] |
| I.12.11 | \[−1, 1\] | \[0, 2π\] |
| I.13.12\* | \[−1, 1\] | \[0.5, 2\] |
| I.15.3x\* | \[−1, 1\] | \[−0.9, 0.9\] |
| I.16.6 | \[−0.8, 0.8\] | \[−0.8, 0.8\] |
| I.18.4\* | \[0.5, 2\] | \[−1, 1\] |
| I.26.2 | \[0, 0.99\] | \[0, 2π\] |
| I.27.6 | \[0.5, 2\] | \[0.5, 2\] |
| I.30.3 | \[0, 4\] | \[0.4π, 1.6π\] |
| I.30.5 | \[−1, 1\] | \[1, 1.5\] |
| I.37.4\* | \[0.1, 1\] | \[0, 2π\] |
| I.40.1\* | \[0, 1\] | \[−1, 1\] |
| I.44.4 | \[0, 1\] | \[0.5, 2\] |
| I.50.26 | \[0, 2π\] | \[0, 1\] |
| II.2.42\* | \[0, 2\] | \[0, 1\] |
| II.11.27 | \[0, 1\] | \[0, 2\] |
| II.35.18\* | \[0, 1\] | \[0, 2\] |
| II.38.3 | \[0, 1\] | \[0.5, 2\] |
| III.10.19\* | \[−1, 1\] | \[−1, 1\] |

**Code availability.** Code, the frozen method file and its checksum (tvs\_kan.py, sha256 ab7d5d76ddead906…), the per-run logs, trained models and edge dumps of all 2850 Feynman runs, the summary scripts that compute every Feynman table from the logs (analyze.py; analyze\_tables.py for the 10-seed tables with and without grid extension), the real-data harness and results, and the package versions of the machine are at github.com/maksym-shevchenko-personal/tvkan. Tag v3 marks the version used for this paper. Tag v3-mixed holds the same method file with the earlier mixed-machine runs, whose harness wrote its per-run JSON to a wrong path (every log ends in a FileNotFoundError after the result line) and saved no models. The harness was fixed, the method file left unchanged, and every run repeated on one machine type (Google Cloud t2d-standard-8, AMD EPYC 7B13). The Feynman and real-data results in Tables 1–3, 5, 7, C1 and E1 come from that rerun; Table 4 uses the rerun’s models; the two voting-off variants of Table 6 ran later on a second VM of the same machine type (results/feynman\_ablation/). Thirteen grid-extension refinements were recomputed later in a 2-core container (Section 4).

## Appendix C: Real, noisy data

All three data sets were run with the frozen v3 method file. The only change is the data term: a weighted Cauchy loss, used in training, every refit and the Occam acceptance test, because these data have outliers and per-point errors. Each method's grid size (3 or 5 intervals) and sparsity multiplier were chosen by 5-fold cross-validation (pulsars) or on a validation split (transits, nuclei); 10 seeds each. Inputs are standardized to z-scores, whereas the Feynman protocol rescales them linearly to \[−1, 1\]; an exploratory rerun with the Feynman scaling is reported below. An earlier, pre-freeze version was developed partly on the pulsar data; v3 was not tuned on any of these sets.

**Data.**

- *Binary pulsars.* 40 binary pulsars with a measured periastron advance ω̇, from the ATNF catalogue v2.9.0. Target log₁₀ ω̇, weighted by its error with a 0.1 dex floor (the masses are unknown). Inputs: log₁₀ P\_b, e, log₁₀ of the mass function, and two physically irrelevant distractors (log₁₀ spin period, log₁₀ dispersion measure). General relativity gives ω̇ ∝ P\_b^(−5/3) (1 − e²)⁻¹ M^(2/3).
- *Exoplanet transits.* 837 planets from the NASA Exoplanet Archive (default parameter set, transiting). Target log₁₀ T₁₄; inputs log₁₀ P, log₁₀ a/R\*, k = R\_p/R\*, the impact parameter b, and 4 distractors (T\_eff, \[Fe/H\], log₁₀ distance, V magnitude). Known: T₁₄ = (P/π) arcsin(√((1 + k)² − b²) / ((a/R\*) sin i)), with b = (a/R\*) cos i.
- *Nuclear binding energies.* 2484 measured nuclei with A ≥ 16 from AME2020. Target B/A in keV; inputs Z, N and the pairing class (+1 even–even, 0 odd A, −1 odd–odd). Reference: the semi-empirical mass formula with 5 fitted coefficients.

**Table C1.** Real data, frozen v3, 10 seeds, medians over seeds, test errors. Each method is shown twice. *z-scores*: inputs standardized to z-scores, the protocol of this appendix. *\[−1, 1\]*: an exploratory rerun with inputs scaled linearly to \[−1, 1\] as in the Feynman protocol, everything else unchanged, decided after looking at the pulsar results. Counts are seeds out of 10; – = not computed or not applicable.

| Data set and measure | TV-KAN, z-scores | TV-KAN, \[−1, 1\] | Without Occam, z-scores | Without Occam, \[−1, 1\] | pykan, z-scores | pykan, \[−1, 1\] | Reference formula |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Pulsars** (log₁₀ ω̇, dex) |  |  |  |  |  |  |  |
| CV error | 0.078 | 0.037 | 0.085 | – | 0.048 | 0.071 | 0.025 (hand-chosen OLS form) |
| Exactly the 3 physical inputs kept | 5 | 10 | 6 | 10 | 9 | 8 | – |
| Slope in log P\_b | −1.69 | −1.68 | −1.69 | −1.68 | −1.69 | −1.69 | −5/3 (GR) |
| Eccentricity edge matched by log(1 − e²) | 1 | 0 | 1 | 0 | 2 | 2 | – |
| **Transits** (log₁₀ T₁₄, dex) |  |  |  |  |  |  |  |
| RMS error | 0.046 | 0.046 | 0.051 | 0.044 | 0.037 | 0.079 | 0.035 (exact formula) |
| Median absolute error | 0.020 | 0.021 | 0.014 | 0.019 | 0.0075 | 0.022 | 0.0023 (exact formula) |
| Radius ratio k kept | 4 | 3 | 5 | 3 | 10 | 10 | – |
| No distractor kept | 6 | 10 | 5 | 10 | 6 | 0 | – |
| Median edges | 5.5 | 5 | 10.5 | 8.5 | 17.5 | 98.5 | – |
| **Nuclei** (B/A, keV per nucleon) |  |  |  |  |  |  |  |
| RMS error | 191 | 187 | 141 | 170 | 85 | 40 | 66 (fitted mass formula) |
| Median absolute error | 22 | 11 | 11 | 8 | 5.8 | 6.3 | 25 (fitted mass formula) |
| Pairing class kept | 0 | 0 | 0 | 0 | 3 | 5 | – |
| Median edges | 5.5 | 7 | 9.5 | 9.5 | 32.5 | 37.5 | – |

**Findings.**

- All networks recover the dominant dependence: on pulsars the slope in log P\_b is −1.69 for every method (GR −5/3); on transits the period and a/R\*; on nuclei the bulk dependence on Z and N.
- TV-KAN's networks are 3–6× smaller than pykan's on transits and nuclei (on pulsars both have about 4 edges), but they are less accurate and drop weak true inputs: the radius ratio k on transits in 6 of 10 seeds, the pairing class on nuclei in all seeds. Without the Occam step nearly the same inputs are lost (k in 5 of 10 seeds, pairing in all), so the Occam step is not the cause.
- The pre-freeze version found the eccentricity edge as log(1 − e²) in 9 of 10 seeds. That version was developed with these data, and v3 does not reproduce it (1 of 10).

**Diagnosis.** On transits, held-out permutation importance shows that k matters in every seed (about +0.5), while voting drives the distractors' importance to about zero late in training. But k's share of attribution is only 2.4–8.8% across seeds, straddling the 3% pruning threshold, while a distractor (T\_eff) can reach 7.5%. So k is lost at the fixed attribution threshold, not by voting. On nuclei the pairing term is lost in every seed. The strong sparsity weight that validation chose (×100) is not the cause: in the rerun with inputs scaled to \[−1, 1\] validation chose ×1 and the term was still lost in every seed, with and without the Occam step. A likelier cause is the fit itself: TV-KAN's error (about 190 keV per nucleon) is larger than the pairing term for most nuclei (about 12/A^1.5 MeV per nucleon, 190 keV at A = 16 and 12 keV at A = 100), so the term carries little attribution; this has not been checked directly.

**Exploratory, not part of v3.** A prototype that accumulates tensor evidence weighted by fit and prunes by importance on 25% of the training data held out kept k in 10 of 10 transit seeds but kept the distractors too (no seed rejected all four; 19.5 edges), and failed on pulsars (0 of 10 correct input sets). A second variant, v3's voting unchanged with the structure decided by importance on the protocol's validation split, has not been run.

**Exploratory: inputs scaled to \[−1, 1\].** The same pipeline and selection, with only the input scaling changed to the Feynman protocol's, all three methods, 10 seeds. Pulsars: TV-KAN keeps exactly the 3 physical inputs in 10 of 10 seeds (5 of 10 with z-scores; pykan 8 of 10), its CV error falls from 0.078 to 0.037 dex (pykan 0.071), and the eccentricity edge is matched by log(1 − e²) in 0 of 10. With z-scores, heavy-tailed inputs (e, the mass function) fall far outside \[−1, 1\], where tanh compresses them; this, not the pruning threshold, caused most of the lost pulsar inputs. Transits: TV-KAN rejects all four distractors in 10 of 10 seeds (6 of 10 before) at unchanged RMS (0.046 dex) but keeps k in only 3 of 10. Nuclei: as above, pairing is lost in every seed. Decided after looking at the pulsar results, so not a held-out test.

**Mercury.** As an independent check of the general-relativistic exponents, Mercury's anomalous perihelion motion was measured without any general-relativistic input from Newcomb's (1882) 58 contact times of 23 transits, 1677–1881, with a purely Newtonian N-body model (Sun, 8 planets, Moon) and one free amplitude for an extra perihelion motion. Result: 45.5″ per century; bootstrap over transits 44.2″ (68% interval 36.9–54.1); leave-one-transit-out 41.4–51.0; literature 42.59 ± 0.5; GR 42.98. On synthetic data with the same dates and weights the fit recovers planted values of 0, 43 and 80″ per century to within about ±2″. The result rests on the ΔT polynomials used as a prior: with ΔT free per transit the anomaly is undetermined. Added to the earlier, pre-freeze pulsar fit of ω ∝ Pᵃ (1 − e²)ᵇ Mᵖ, it gives a mass exponent p = 0.58 (0.41–0.67); with the literature anomaly, p = 0.674 (0.647–0.701); GR 2/3. This joint fit has not been redone with v3. Masses were not identifiable from the pulsar catalogue alone (earlier version).

## Appendix D: Optimizer check

Each of the 200 outer L-BFGS steps runs up to 20 inner iterations, and the annealing and tensor updates change the objective between outer steps while L-BFGS keeps its curvature history. To check that this does not drive the result, formula I.12.11 was trained without the Occam step, seeds 0–2, with (a) the v3 optimizer, (b) L-BFGS with its history reset after every tensor update, and (c) Adam with the same schedule, each with voting on and off.

**Table D1.** Final edges, I.12.11, seeds 0 / 1 / 2, no Occam step.

|  | L-BFGS (v3) | L-BFGS, history reset | Adam |
| --- | --- | --- | --- |
| With voting | 8 / 10 / 11 | 7 / 8 / 7 | 7 / 7 / 8 |
| Without voting | 17 / 18 / 23 | – | 4 (31% error) / 8 / 15 |

With voting all three optimizers end at 7–11 edges; without it L-BFGS ends at 17–23, and Adam's results scatter from a wrong 4-edge graph to 15 edges. On this formula and these three seeds the compression therefore comes from voting, not from the stale curvature history (other formulas were not checked); resetting the history makes the graph slightly smaller, not larger.

## Appendix E: Structure tests with 8–10 inputs

After the v3 freeze, before any tuning, we added synthetic tasks that test what two-input formulas cannot: modules, links between modules, a feature shared by several outputs, pairwise products and a weak term. Inputs are drawn from U\[−1, 1\] and targets are noiseless; the network is \[n\_in, 20, 10, n\_out\] and the protocol is that of the Feynman set (sparsity weight chosen on validation, 10 seeds, 5 grid intervals, no grid extension). A run solves a task when its relative test RMSE is below 0.01. The voting-off variant (all votes fixed to 1, everything else unchanged, with and without the Occam step) is run here under the full protocol.

- *Modules* (8 inputs, 2 unused): tanh(sin πx₀ + 0.7x₁² + x₂) + 0.8 sin(1.2(x₃ + 0.8x₄² − 0.6x₅)).
- *Link*: modules + c·x₂x₃ with c = 0.5 and 0.2, a product across the two modules.
- *Shared feature* (3 outputs): h = sin πx₀ + 0.6x₁² + 0.5 tanh 2x₂, outputs tanh(h + 0.6x₃), sin 1.3h + 0.5x₄² and (h − 0.5x₅)². It is harder than the feature-sharing task of the development set: three outputs, terms outside the nonlinearity and two unused inputs.
- *Ring*: the sum of cᵢ xᵢ x₍ᵢ₊₁₎ over i = 0…7 (indices mod 8), cᵢ = 1 − 0.07i: eight pairwise products.
- *Weak term* (10 inputs): the standardized modules task + 3ε·x₁x₈, with ε = 0.0026, 0.0078 and 0.026 of the fit error.

**Table E1.** Runs out of 10. Task rows: runs solved, with median edges in parentheses. Links: runs solved / runs in which the strongest cross-module coupling is the true link. Ring: runs solved, with median relative RMSE in parentheses. Structure rows (thresholds fixed before any run): *false coupling* = mixed second differences across the modules at least 0.05 of those within them; *h in one node* = some hidden node correlates with the shared feature h at |r| ≥ 0.95; *branches pure* = each output depends on its own extra input (x₃, x₄ or x₅) and on no other output’s; *true pairs* = how many of the 8 ring pairs are among the 8 strongest of the 28 input pairs, median over seeds (min–max).

| Task | TV-KAN | TV-KAN without Occam | pykan | pykan + Occam | BIMT-KAN | No voting | No voting + Occam |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Modules | 10 (9) | 10 (10) | 9 (9) | 9 (8) | 9 (16) | 5 (20) | 5 (8.5) |
| Modules: false coupling | 0 | 0 | 1 | 0 | 0 | 2 | 2 |
| Link c = 0.5 | 0 / 8 | 2 / 8 | 9 / 9 | 2 / 3 | 3 / 9 | 0 / 0 | 0 / 0 |
| Link c = 0.2 | 0 / 2 | 0 / 3 | 0 / 8 | 0 / 8 | 4 / 7 | 0 / 0 | 0 / 0 |
| Shared feature | 2 (17.5) | 2 (19.5) | 1 (19.5) | 1 (14) | 2 (39) | 7 (55) | 7 (22.5) |
| Shared: h in one node | 10 | 10 | 8 | 7 | 10 | 10 | 10 |
| Shared: branches pure | 2 | 2 | 1 | 1 | 0 | 8 | 6 |
| Ring | 0 (0.94) | 0 (0.49) | 0 (0.033) | 0 (0.033) | 1 (0.012) | 0 (0.98) | 0 (1.0) |
| Ring: true pairs of 8 | 3 (2–3) | 6 (3–7) | 8 (3–8) | 8 (2–8) | 8 (8–8) | 3 (2–3) | 3 (2–3) |
| Weak term found, any ε | 0 | 0 | 0 | 0 | – | 0 | 0 |

- **Modules.** TV-KAN solves all 10 seeds with no false coupling between the modules. Without voting 5 of 10 are solved and 2 runs couple the modules falsely. At 10 seeds this is a trend, not a significant difference (5 : 0 discordant pairs, p = 0.06).
- **Shared feature.** The feature itself is found: in every TV-KAN run a hidden node matches h (|r| ≥ 0.95), as with voting off. What fails is the routing of the per-output terms: the branches are pure in 2 of 10 runs against 8 of 10 with voting off, and the term 0.5·x₅² is often lost. Here the effect of voting is reversed: 2 runs solved with it against 7 without (0 : 5 discordant pairs, p = 0.06).
- **A cross-module product.** The c = 0.5 link is found in 8 of 10 seeds at about the right strength (0.92 c), but fitted below the threshold in none with the Occam step and in 2 without it, against 9 for pykan (discordant pairs 0 : 7, p = 0.016). The weaker c = 0.2 link is found in 2–3 seeds against 8.
- **Sums of pairwise products.** The ring consists only of interactions, and there TV-KAN's structure fails, not only its fit: its networks rank 3 of the 8 true pairs among the 8 strongest (2–3 across seeds), against all 8 in 6 of 10 seeds for pykan and in 10 of 10 for BIMT. Without the Occam step voting keeps more of them (6 of 8, against 3 with voting off), and the Occam step cuts them back to 3. v3 does not represent a sum of pairwise products.
- **Weak term.** No method finds it at any ε, and none reports a false one.

Under the full protocol, voting tends to help on modules (10 against 5 of 10) and to hurt on the shared feature (2 against 7), neither significant at 10 seeds; sums of pairwise products are v3’s clear failure; and with or without voting v3 cuts the weakest parts of a function. *Exploratory, not v3:* a 3-seed screening of the voting schedule on these tasks found that a wider final field (σ ending at 2 instead of 1) solves the shared feature and the c = 0.5 link in 3 of 3 seeds without harming modules, that a softer stick (m = 1) finds the c = 0.2 link in 3 of 3 seeds at nearly the right strength but not to the threshold, and that no setting fixes the ring. Having been used for this tuning, the tasks are development tasks for any next version.
