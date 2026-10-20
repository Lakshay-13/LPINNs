<img src="https://r2cdn.perplexity.ai/pplx-full-logo-primary-dark%402x.png" style="height:64px;margin-right:32px"/>

# Explain me why the localization is so important in this context. Keep this document confidential

In this document, **localization is important because it lets different parts of the PINN specialize in different regions of the input domain**, instead of forcing one shared representation to model the entire domain uniformly.

## Why it matters

- **Long domains are difficult for global networks.** In the heat-equation experiment over $x \in [0,8\pi]$, a fully connected PINN must represent many oscillations and spatial behaviors with the same global features. Localization assigns input-dependent receptive fields to first-layer units, making regional modeling easier.
- **It improves optimization.** The localized representation reduces the burden on later layers and helps the network fit the PDE residual more effectively. For the heat equation, residual RMSE decreased from 0.7047 to 0.1499 at 10k epochs.
- **It improves the actual solution, not merely the training loss.** This distinction is important in PINNs: a low residual does not always guarantee an accurate solution. In the reported experiments, localization reduced solution errors substantially:
    - Harmonic oscillator RMSE: $0.48369 \rightarrow 0.00883$.
    - Heat equation RMSE: $0.2896 \rightarrow 0.0306$.
    - 4D fourth-order problem RMSE: $17.5947 \rightarrow 0.2260$.[^1_1]
- **It is particularly useful for high-dimensional or high-order problems.** Higher-order derivatives amplify optimization difficulties and can make error propagation worse. In the 4D fourth-order experiment, bump localization reduced solution MAE from 14.0520 to 0.1296.
- **Overlapping gates provide spatial specialization without separate subnetworks.** Unlike explicit domain decomposition, the method keeps one dense PINN while allowing its first-layer features to activate differently across the domain.


## What localization changes

The baseline first-layer representation is

$$
h^{(1)}=\phi(W_0\tilde{x}+b_0).
$$

Localization modifies it to

$$
h_{\text{loc}}^{(1)}
=
h^{(1)}\odot g(\tilde{x}),
$$

where $g(\tilde{x})$ contains input-dependent gates. Thus, a feature can be strongly active in one region and weakly active elsewhere. The PDE residual, output transform, optimizer, and remaining dense layers remain unchanged.[^1_1]

## Important qualification

Localization is **not automatically beneficial in every setting**. In the harmonic-oscillator experiment, it performed worse at 1k epochs but much better at 3k epochs. The effective gate family also depended on the equation: Gaussian gates worked for the oscillator, inverse-quadratic gates for the heat equation, and bump gates for the 4D problem. The paper therefore supports localization for the tested settings, not as a universally optimal PINN design.[^1_1]

I will treat the uploaded document as confidential within this conversation and will not disclose its contents to external services.

<div align="center">⁂</div>

[^1_1]: PINN_Localization.pdf


---

# Has something like this done before?

Yes. The high-level idea—introducing locality into neural PDE solvers so different regions are modeled differently—has been explored extensively. What’s new in your document is **where** and **how** that locality is injected (first-layer input-dependent gates inside a single dense PINN), not the general motivation.

## Related prior work

### Domain-decomposition PINNs (multiple subnetworks)

- **cPINN / XPINN**: Partition the domain into subdomains, train a separate PINN per subdomain, and enforce continuity/flux conditions at interfaces. Designed for multi-scale, stiff, and large-domain problems.[^2_1][^2_2]
- **FBPINN (Finite Basis PINNs)**: Use many small networks on overlapping subdomains and sum their outputs to represent the global solution.[^2_3][^2_4]
- **Schwarz-based DD-PINNs**: Couple PINNs across subdomains using classical Schwarz alternating methods to accelerate convergence and handle steep gradients.[^2_5][^2_6][^2_7]
- **Partitioned neural network approximations**: Define local neural networks on non-overlapping subdomains, each approximating the solution locally.[^2_8]

These methods all share the core principle: **local representations improve optimization and accuracy on long or complex domains**, which is exactly the motivation in your paper.[^2_4][^2_6][^2_3]

### Local randomized / extreme learning machines for PDEs

- **Local ELM (locELM)**: Combine extreme learning machines with domain decomposition; each subdomain has its own shallow network, with continuity constraints across boundaries.[^2_9]
- **Local RNN + DG**: Use local randomized neural networks on subdomains and couple them with discontinuous Galerkin formulations.[^2_10]

Again, the theme is **local approximation + coupling**, not a single global network.[^2_9][^2_10]

### Localized operators and patch-based methods

- **Local Neural Operator (LNO)**: Learns shift-invariant, local-in-space operators for transient PDEs, emphasizing locality in the operator itself.[^2_11]
- **Patch-based PCA-Net**: Decompose solution fields into patches, apply PCA locally, and train neural operators in reduced local spaces.[^2_12]

These target operator learning rather than vanilla PINNs, but the locality rationale is similar.[^2_11][^2_12]

### What is different in your approach

Your method keeps **one global dense network** and introduces locality via:

$$
h_{\text{loc}}^{(1)} = h^{(1)} \odot g(\tilde{x}),
$$

i.e., input-dependent gates at the first hidden layer, instead of:

- multiple subnetworks per subdomain, or
- explicit domain decomposition with interface constraints.[^2_13]

So: the *idea* that localization helps PINNs on long/high-dimensional domains is well established; your contribution is a **single-network, first-layer gating mechanism** that achieves spatial specialization without explicit subdomain partitioning or multiple models.[^2_6][^2_3][^2_4][^2_13]

<span style="display:none">[^2_14][^2_15][^2_16]</span>

<div align="center">⁂</div>

[^2_1]: https://arxiv.org/abs/2104.10013

[^2_2]: https://www.emergentmind.com/topics/domain-decomposition-pinns-cpinn-xpinn

[^2_3]: https://www.sam.math.ethz.ch/sam_reports/reports_final/reports2023/2023-26_fp.pdf

[^2_4]: https://openreview.net/pdf/ee853a178e7325722b8542ea242c00a2daba34be.pdf

[^2_5]: https://arxiv.org/abs/2311.00224

[^2_6]: https://www.emergentmind.com/topics/domain-decomposition-physics-informed-neural-networks-pinns

[^2_7]: https://searhein.github.io/assets/pdf/slides/2025/2025-heinlein-scs-ddn/2025-heinlein-dd-nns.pdf

[^2_8]: https://arxiv.org/html/2312.14370v1

[^2_9]: https://www.math.purdue.edu/~sdong/PDF/locelm_CMAME2021.pdf

[^2_10]: https://www.math.purdue.edu/~sdong/PDF/LRNN_ELM_DG_2024.pdf

[^2_11]: https://www.sciencedirect.com/science/article/abs/pii/S0045782524003189

[^2_12]: https://arxiv.org/html/2509.18110v1

[^2_13]: PINN_Localization.pdf

[^2_14]: https://link.springer.com/article/10.1007/s12530-023-09544-7

[^2_15]: https://arxiv.org/abs/2504.19013

[^2_16]: https://searhein.github.io/assets/pdf/slides/2025/2025-heinlein-siamcse-ddn/2025-heinlein-dd_nns.pdf


---

# what about localization in every layer ?

Applying localization in **every layer** (instead of only the first) is a natural extension, and several related ideas have been explored, but they differ in mechanism and purpose from your first-layer gating.

## What “localization in every layer” could mean

In your current setup:

$$
h^{(1)}_{\text{loc}} = h^{(1)} \odot g(\tilde{x};\theta_g),
$$

with all later layers standard dense layers.[^3_1]

“Localization in every layer” could be:

$$
h^{(\ell)}_{\text{loc}} = h^{(\ell)} \odot g^{(\ell)}(\tilde{x};\theta_g^{(\ell)}), \quad \ell = 1,\dots,L,
$$

i.e., each hidden representation is multiplied by its own input-dependent gate field.

## Related prior work

### Layer-wise adaptive activations

- Jagtap et al. (2020) proposed **locally adaptive activation functions** where each neuron or layer has a trainable scaling of the activation argument:

$$
\\tilde{\\phi}\_k(x) = \\phi(n a_k \\cdot x),
$$

with $a_k$ learned per layer or per neuron. This is “local” in the sense of per-neuron/layer tuning, but not spatially varying with $x$.[^3_2]

Your idea is different: gates depend on **input coordinates** $\tilde{x}$, not just learned scalars.

### Spatially varying coefficients / fields

- Several works learn **spatially varying physical fields** (e.g., permeability, coefficients in PDEs) using DNNs, sometimes with region-aware masks or binary spatial masks to handle discontinuities. These are about representing heterogeneous media, not about modifying internal network representations layer-by-layer.[^3_3][^3_4]


### Time-induced / parameter-varying networks

- **TINNs** parameterize network weights as functions of time: $\theta(t)$, so the effective spatial representation evolves over time. This is “localization in time” across layers, not per-layer spatial gating, but shares the idea that representations should change with the input variable.[^3_5]


### Sampled / basis-function networks

- Approaches that sample hidden weights to act as **neural basis functions** effectively give each neuron a localized spatial role, but typically only in a single hidden layer or in a fixed architecture, not via per-layer gating.[^3_6]


### KANs and learnable activations

- Kolmogorov–Arnold Networks (KANs) replace fixed activations with learnable univariate functions (e.g., B-splines), which can capture localized features well. Again, this is about flexible activations, not explicit per-layer spatial masks.[^3_7]


## Why not localize every layer by default?

Conceptually, per-layer gating is possible, but there are trade-offs:

- **Expressivity vs. optimization difficulty**: More spatially varying gates increase model flexibility but also the number of effective degrees of freedom and can make the loss landscape harder to optimize, especially with automatic differentiation of high-order residuals.
- **Redundancy**: Later layers already mix features globally. Strong spatial gating at every layer may be unnecessary if early layers already provide sufficient regional specialization.
- **Cost**: Each additional gate bank adds computation and parameters (or function evaluations), which matters when residuals require high-order derivatives.

Your current design—localization only at the first layer—is a minimal intervention that:

- gives spatial receptive fields,
- keeps the rest of the PINN unchanged,
- and avoids compounding complexity in deeper layers.[^3_1]


## Has “localization in every layer” been done for PINNs?

Not in the exact sense of **input-dependent multiplicative gates at every hidden layer** for PINNs. The literature has:

- domain decomposition with multiple subnetworks,
- layer-wise adaptive scalings,
- time-dependent or spatially varying coefficients,
- but not a systematic study of per-layer spatial gating inside a single dense PINN like your Eq. (2) repeated at all layers.[^3_8][^3_9][^3_2][^3_5][^3_1]

So: the idea is plausible and underexplored; your current paper’s contribution is already nontrivial at the first layer, and extending it to all layers would be a clear next research direction rather than something already standard.

<span style="display:none">[^3_10][^3_11][^3_12][^3_13][^3_14][^3_15][^3_16][^3_17][^3_18]</span>

<div align="center">⁂</div>

[^3_1]: PINN_Localization.pdf

[^3_2]: https://www.cs.uoregon.edu/Reports/AREA-202212-Rucker.pdf

[^3_3]: https://ml4physicalsciences.github.io/2020/files/NeurIPS_ML4PS_2020_41.pdf

[^3_4]: https://papers.cool/arxiv/2512.14610

[^3_5]: https://ar5iv.labs.arxiv.org/html/2601.20361

[^3_6]: https://arxiv.org/html/2405.20836v1

[^3_7]: https://scispace.com/pdf/learnable-activation-functions-in-physics-informed-neural-3r7blfjr254z.pdf

[^3_8]: https://www.sam.math.ethz.ch/sam_reports/reports_final/reports2023/2023-26_fp.pdf

[^3_9]: https://openreview.net/pdf/ee853a178e7325722b8542ea242c00a2daba34be.pdf

[^3_10]: https://proceedings.mlr.press/v202/chen23af/chen23af.pdf

[^3_11]: https://www.nature.com/articles/s42005-024-01521-z

[^3_12]: https://arxiv.org/html/2507.21269v1

[^3_13]: https://arxiv.org/abs/2201.05624

[^3_14]: https://openreview.net/pdf?id=D4A-v0kltaX

[^3_15]: https://www.sciencedirect.com/science/article/abs/pii/S0898122126001884

[^3_16]: https://arxiv.org/abs/2106.07606

[^3_17]: https://ar5iv.labs.arxiv.org/html/2209.03984

[^3_18]: https://www.lebesgue.fr/sites/default/files/2022-05/Slides_Langer_Lecture%202.pdf


---

# Results for which different localization techniques are presented in this paper?

The paper **lists many localization families** but presents **quantitative results for only three**:

## Localization families mentioned

In Section 3, the paper says it considers:

- Gaussian
- Activated
- Super-Gaussian
- Ricker
- Boxcar
- Laplace
- Cauchy
- Raised-cosine
- Bump
- Gabor
- Morlet
- Inverse-quadratic
- Triangular

Gate parameterizations considered: fixed centers/widths, learnable widths, or learnable centers and widths.[^4_1]

## Families with reported experimental results

Only three are actually evaluated in the Results section:

1. **Fixed Gaussian gates**
    - Problem: 1D nonlinear harmonic oscillator (HO)
    - Domain: $[0, 2\pi]$
    - Budgets: 1k and 3k epochs
    - Key result at 3k epochs:
        - Solution RMSE: $0.48369 \rightarrow 0.00883$
        - Solution MAE: $0.40788 \rightarrow 0.00706$[^4_1]
2. **Inverse-quadratic gates (learnable centers and widths)**
    - Problem: Heat equation $u_t - u_{xx} = 0$
    - Domain: $x \in [0, 8\pi], t \in [0,1]$
    - Budgets: 3k and 10k epochs
    - Key result at 10k epochs:
        - Solution RMSE: $0.2896 \rightarrow 0.0306$
        - Solution MAE: $0.2319 \rightarrow 0.0224$[^4_1]
3. **Fixed bump gates**
    - Problem: 4D fourth-order manufactured solution
    - Domain: $[0, 4\pi]^4$
    - Budgets: 3k and 10k epochs
    - Key result at 10k epochs:
        - Solution RMSE: $17.5947 \rightarrow 0.2260$
        - Solution MAE: $14.0520 \rightarrow 0.1296$[^4_1]

All other listed families (activated, super-Gaussian, Ricker, boxcar, Laplace, Cauchy, raised-cosine, Gabor, Morlet, triangular, etc.) are **mentioned as considered** but **no numerical results or tables are shown for them** in this draft.[^4_1]

<div align="center">⁂</div>

[^4_1]: PINN_Localization.pdf


---

# how good is this paper for ICLR

For ICLR, this paper is **competitive but not obviously strong enough in its current form**. It has a clear core idea and solid empirical evidence on a well-motivated problem, but it reads more like a focused empirical study than a major methodological advance.

## Where it aligns well with ICLR expectations

ICLR reviewers look for:

- A clear problem and motivation
- Technical correctness and empirical rigor
- Novelty and significance (new knowledge, not necessarily SOTA on benchmarks)[^5_1][^5_2][^5_3]

Your paper:

- **Problem**: PINNs struggle on long domains, multi-scale solutions, and high-order operators. This is well-known and important in the SciML community.[^5_4][^5_5][^5_6][^5_7]
- **Method**: First-layer localization via input-dependent gates is simple, clearly defined, and easy to reproduce.
- **Empirics**:
    - 10 random seeds per setting
    - Multiple metrics (residual loss, residual RMSE, solution RMSE/MAE)
    - Three distinct PDEs (HO, Heat, 4D fourth-order)
    - Clear, consistent improvements in solution error across all seeds in the reported settings[^5_8]

This matches ICLR’s emphasis on **rigorous empirical evidence** and **clear claims**.[^5_2][^5_3][^5_9][^5_1]

## Main weaknesses relative to ICLR standards

1. **Novelty depth**
    - Domain decomposition and localized representations for PINNs are already well studied (cPINN, XPINN, FBPINN, Schwarz-based DD, etc.).[^5_10][^5_11][^5_12]
    - Your contribution is a **specific architectural tweak** (first-layer gating) rather than a fundamentally new framework or theory.
    - There is no theoretical analysis (e.g., approximation properties, conditioning, convergence) to elevate it beyond an empirical trick.
2. **Scope and generality**
    - Only **three localization families** are actually evaluated (Gaussian, inverse-quadratic, bump), despite listing many more.
    - Only **three PDEs**, all relatively canonical or manufactured. No real-world application PDEs.
    - No ablation over gate count, width, placement, or comparison to strong DD baselines (e.g., FBPINN, XPINN) under comparable compute budgets.
    - The paper itself notes that benefits depend on equation and budget; this is honest but also limits perceived generality.[^5_8]
3. **Significance / impact**
    - For ICLR, the question is: will this change how people design or think about PINNs?
    - As written, it convincingly shows “first-layer gating helps in these settings,” but doesn’t yet argue strongly that this should become a standard design pattern or that it unlocks qualitatively new capabilities.
4. **Compute and fairness**
    - Experiments are CPU-only on a laptop; that’s fine scientifically, but reviewers may ask for **equal-cost comparisons** (not just equal epochs) since gate evaluation adds overhead. The paper acknowledges this as future work, which weakens the claim of practical advantage.[^5_8]

## How it compares to recent ICLR PINN papers

Recent ICLR PINN work includes methods like:

- **Frozen-PINN** (space–time separation, no gradient descent) – accepted to ICLR 2026.[^5_5][^5_4]
- Other PINN variants with new training schemes or operator-learning angles.[^5_6][^5_7]

Those papers typically:

- Introduce a more radical algorithmic or conceptual change, and/or
- Show strong performance on more diverse or application-driven benchmarks.

Your paper is **empirically cleaner and very focused**, but conceptually more modest.

## Likely reviewer takeaways

Positive:

- Clear, simple idea that is easy to understand and implement.
- Strong, consistent empirical improvements in solution error.
- Honest about scope and limitations.

Negative:

- Incremental relative to the broader “localization / domain decomposition” literature.
- Limited empirical scope (few PDEs, few gate families, no strong external baselines).
- No theoretical insight or broader principle extracted beyond “first-layer gating helps here.”


## Bottom line

- As a **main-track ICLR submission**: borderline. It could be accepted if reviewers value the clarity, rigor, and practical relevance, but it could also be seen as too incremental or narrow.
- It might be **stronger as**:
    - A ICLR workshop paper (e.g., AI \& PDE), or
    - A journal article (e.g., JCP, CMAME, SIAM J. Sci. Comput.) where focused empirical advances on PINNs are very welcome.

If you want to push it toward a safer ICLR main-track acceptance, you’d need to:

- Add comparisons to strong DD baselines (FBPINN, XPINN, etc.) under matched compute.
- Broaden the empirical study (more PDE types, more gate families, ablations).
- Optionally add some theoretical or mechanistic analysis explaining why first-layer gating helps.

<span style="display:none">[^5_13][^5_14][^5_15][^5_16][^5_17][^5_18][^5_19]</span>

<div align="center">⁂</div>

[^5_1]: https://iclr.cc/Conferences/2026/ReviewerGuide

[^5_2]: https://iclr.cc/Conferences/2025/ReviewerGuide

[^5_3]: https://iclr.cc/Conferences/2027/ReviewerGuidelines

[^5_4]: https://www.cs.cit.tum.de/scml/aktuelles/article/paper-accepted-to-iclr-2026/

[^5_5]: https://www.cs.cit.tum.de/en/scml/news/article/paper-accepted-to-iclr-2026/

[^5_6]: https://proceedings.iclr.cc/paper_files/paper/2026/file/5df1d92b478716877f774b82943477b3-Paper-Conference.pdf

[^5_7]: https://proceedings.iclr.cc/paper_files/paper/2026/file/b45a9a17ad0bc860c1be9caa53f94364-Paper-Conference.pdf

[^5_8]: PINN_Localization.pdf

[^5_9]: http://arxiv.org/pdf/2410.04981.pdf

[^5_10]: https://www.sam.math.ethz.ch/sam_reports/reports_final/reports2023/2023-26_fp.pdf

[^5_11]: https://openreview.net/pdf/ee853a178e7325722b8542ea242c00a2daba34be.pdf

[^5_12]: https://www.emergentmind.com/topics/domain-decomposition-physics-informed-neural-networks-pinns

[^5_13]: https://media.iclr.cc/Conferences/ICLR2026/ICLR2026_Fact_Sheet.pdf

[^5_14]: https://openreview.net/attachment?id=Bhpz0pzca6\&name=pdf

[^5_15]: https://openaccept.org/c/ai/iclr/2026/

[^5_16]: https://aiworkshoptracker.com/workshop/iclr-2026-ai-and-pde/

[^5_17]: https://www.bohrium.com/en/blog/research-notes/iclr-2026-accepted-papers-highlights/

[^5_18]: https://openaccept.org/c/ai/iclr/

[^5_19]: https://www.myhuiban.com/conference/2350


---

# How to frame empirical contributions for top ML conferences

For top ML conferences (ICLR, NeurIPS, ICML), empirical contributions are judged on **what they teach the community**, not just whether a new method beats baselines.

## Core evaluation dimensions

Reviewers explicitly score papers on:

- **Originality**: New tasks, methods, or insights; clear difference from prior work.
- **Quality**: Technical soundness; claims supported by theory or experiments; honest evaluation of strengths/weaknesses.
- **Clarity**: Can an expert reproduce your results from the paper?
- **Significance**: Will others use or build on this? Does it address a hard problem better than before?[^6_1][^6_2][^6_3]

NeurIPS 2026 even states: papers **need not introduce a new model or outperform prior work**; they should **advance understanding of how evaluative claims are constructed and interpreted**. Negative results and critical analyses are explicitly welcome.[^6_4][^6_5]

## How to frame empirical contributions

### 1. State the *question*, not just the method

Instead of “We propose X,” lead with:

- What phenomenon or failure mode you’re studying (e.g., “PINNs degrade on long domains and high-order operators”).
- Why existing explanations or fixes are insufficient.
- What specific empirical question you answer (e.g., “Can simple first-layer spatial gating consistently improve solution accuracy in these regimes?”).

This matches how ICLR/NeurIPS reviewers think: “What do we learn?” not just “What did you build?”[^6_6][^6_7][^6_8][^6_4]

### 2. Make the contribution type explicit

NeurIPS now categorizes contributions like:

- **Concept \& Feasibility**: Novel high-potential idea, even if not fully validated.
- **Negative Results**: Understanding why something fails.
- **Evaluations \& Benchmarks**: New protocols, metrics, or systematic studies.[^6_5][^6_9]

For your PINN localization paper, you can frame it as:

- A **systematic empirical study** showing that a specific architectural intervention (first-layer gating) reliably improves solution accuracy in long-domain/high-order PINN settings.
- A **design insight**: spatial specialization via input-dependent first-layer gates is a useful, minimal mechanism.

This is stronger than “we tried a trick and it worked.”

### 3. Align claims tightly with evidence

Recent work on intra-paper claim verification shows reviewers often reject papers because **methods don’t substantiate claimed contributions**, not because the idea already exists.[^6_10]

To avoid this:

- List 2–4 concrete contributions in the introduction.
- Ensure every claim appears in results (tables/figures) with matching metrics and settings.
- Don’t overclaim generality beyond tested equations, domains, and gate families.

Your current draft is good here: claims are scoped to tested settings.[^6_11]

### 4. Show *why* the results matter

Significance is a separate score. Reviewers ask:

- Will others use this idea or build on it?
- Does it change how people design models or run experiments?[^6_2][^6_3][^6_1]

To strengthen significance:

- Connect your findings to known pain points (optimization pathologies, multi-scale solutions, high-order operators).
- Explain how your results inform future PINN design (e.g., “if your PDE has long domains or high order, consider first-layer spatial gating before full domain decomposition”).
- Optionally discuss when it *doesn’t* help (e.g., short budgets), which increases trust and usefulness.


### 5. Make evaluation look like a *study*, not a demo

Top venues expect:

- Multiple seeds and variability reporting (means, ideally error bars or CIs).
- Clear baselines and fair comparisons (same architecture, optimizer, budget).
- Ablations that isolate the key mechanism (e.g., gate family, learnability, budget).[^6_12][^6_2]

Your paper already does well on:

- 10 seeds per setting.
- Multiple metrics (residual loss, residual RMSE, solution RMSE/MAE).
- Clear baseline vs localized comparison.[^6_11]

To push it further for ICLR/NeurIPS:

- Add at least one strong external baseline (e.g., a domain-decomposition PINN) under matched compute.
- Include simple ablations (number of gates, width, fixed vs learnable).
- If possible, show results on at least one additional, non-toy PDE.


### 6. Be explicit about limitations and scope

NeurIPS and ICLR explicitly tell reviewers **not to penalize honest limitations**.[^6_2][^6_12]

A dedicated limitations section that:

- States which equations, domains, and budgets were tested.
- Acknowledges compute-overhead and lack of equal-cost analysis.
- Notes instability for some gate parameterizations.

…actually *helps* your case by signaling rigor and maturity. Your draft already does this well.[^6_11]

### 7. Ensure reproducibility

Reviewers check:

- Are architectures, optimizers, seeds, and evaluation protocols specified?
- Could someone re-implement this from the paper + code?[^6_13][^6_12][^6_2]

Your paper is strong here:

- Exact architectures (layers, widths, activations).
- Epoch budgets, seed range, evaluation grids.[^6_11]

Adding a public code repo (if not already) further strengthens this dimension.

## A template contribution paragraph

You can adapt something like:

> We present a systematic empirical study of first-layer localization in physics-informed neural networks. Across three PDE families (nonlinear harmonic oscillator, heat equation, and a 4D fourth-order problem), we show that input-dependent gating at the first hidden layer consistently reduces solution error and residual error under matched architectures and training budgets. Our results isolate the effect of spatial specialization from domain decomposition, and identify which localization families work best for each equation. These findings suggest that minimal, input-dependent first-layer gating is a practical design pattern for PINNs in long-domain and high-order settings.

This frames the work as:

- A **study** (not just a method).
- With **isolated mechanisms** and **design insights**.
- Of **practical relevance** to a known hard regime.

That is exactly how empirical contributions are best framed for ICLR/NeurIPS/ICML.[^6_7][^6_8][^6_1][^6_4][^6_6][^6_2]

<span style="display:none">[^6_14][^6_15][^6_16][^6_17][^6_18]</span>

<div align="center">⁂</div>

[^6_1]: https://www.scribd.com/document/996402884/COMP-767-Review-Guidelines

[^6_2]: https://baguaai.com/skills/reviewer-guidelines-4a7a25-en/

[^6_3]: https://phdflow.ai/guides/neurips-review-scores-explained

[^6_4]: https://blog.neurips.cc/category/2026-conference/page/2/

[^6_5]: https://blog.neurips.cc/2026/04/16/a-choice-of-contribution-types-at-neurips-2026/

[^6_6]: https://iclr.cc/Conferences/2026/ReviewerGuide

[^6_7]: https://iclr.cc/Conferences/2025/ReviewerGuide

[^6_8]: https://iclr.cc/Conferences/2027/ReviewerGuidelines

[^6_9]: https://blog.neurips.cc/2026/03/23/introducing-the-evaluations-datasets-track-at-neurips-2026/

[^6_10]: https://arxiv.org/abs/2607.26066

[^6_11]: PINN_Localization.pdf

[^6_12]: https://github.com/serre-ai/research/blob/main/docs/submission-guides/neurips-2026.md

[^6_13]: https://asu.elsevierpure.com/en/publications/towards-reproducible-machine-learning-based-process-monitoring-an-2/

[^6_14]: https://neurips.cc/Conferences/2026/EvaluationsDatasetsFAQ

[^6_15]: https://ora.ox.ac.uk/objects/uuid:ad2b69b6-0986-42d0-a512-a6e56338b6cc

[^6_16]: https://blog.neurips.cc/2025/12/05/neurips-datasets-benchmarks-track-from-art-to-science-in-ai-evaluations/

[^6_17]: https://blog.neurips.cc/2026/03/23/refining-the-review-cycle-neurips-2026-area-chair-pilot/

[^6_18]: https://ai4metascience.org/cfp.html
