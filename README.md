# GC-RIO

**GC-RIO** is a Geometry-Conditioned Resolution-Invariant Operator for learning parameterized boundary value problem (BVP) solution operators on complex local domains. It is designed for engineering settings where repeated high-fidelity finite-element simulations are expensive, local geometries vary across components, and the prediction target is not only a physical field but also an engineering decision such as risk ranking.

The method was developed for cross-geometry generalization on irregular 2D and 3D domains, with validation on a 2D Darcy flow benchmark and real aerospace local structural domains including wing and fuselage components from different aircraft platforms.

## What GC-RIO Solves

Many practical engineering analyses are local rather than global. For example, aircraft structural design often needs stress or pressure fields on selected wing sections, fuselage frames, or other critical subdomains under many load cases. Standard neural operators are difficult to use in this setting because:

- the local domains are geometrically different and may be non-Euclidean or irregularly discretized;
- the available boundary/load information is often macroscopic rather than a full nodal boundary field;
- the mesh resolution may change between training, testing, and engineering deployment;
- design decisions often depend on relative risk priority, not only pointwise field error.

GC-RIO addresses this setting by learning a transferable operator conditioned on geometric context.

## Method Overview

GC-RIO combines geometric encoding, latent regularization, conditional spectral learning, and engineering priors.

1. **Domain-load functional embedding**
   - Encodes irregular local geometries with graph-based geometric features.
   - Embeds macroscopic boundary/load descriptors into the same representation space as the local geometry.

2. **Discretisation-invariant regularization**
   - Maps irregular point-cloud or mesh features into a structured latent representation.
   - Reduces sensitivity to different mesh resolutions and supports joint learning across heterogeneous local domains.

3. **Geometric contextual prior extraction**
   - Learns geometric context from reference local domains.
   - Uses the context vector as transferable prior knowledge for unseen or weakly observed geometries.

4. **Geometry-conditioned spectral operator**
   - Uses a geometry-modulated Fourier neural operator style backbone.
   - Dynamically modulates spectral integration kernels according to geometric context.

5. **Physical-domain pullback and engineering decision support**
   - Projects the learned latent representation back to the original irregular physical domain.
   - Couples field prediction with stress exceedance statistics and risk ranking for engineering-oriented evaluation.

## Suitable Use Cases

GC-RIO is intended for research and engineering workflows such as:

- fast surrogate modeling for parameterized BVPs on irregular local domains;
- structural stress or pressure field prediction under many load or boundary cases;
- cross-section or local-component analysis in aerospace structures;
- cross-geometry prediction where training and test domains are not identical;
- multi-resolution inference where the available mesh or point sampling changes;
- inverse design, safety screening, and risk-priority ranking that require repeated evaluations.

## Less Suitable Use Cases

GC-RIO is not meant to replace a verified high-fidelity solver in final certification. It is also less appropriate when:

- all domains share a simple regular grid and no cross-geometry transfer is needed;
- the target is a single fixed geometry with abundant labeled simulations;
- the available data do not include consistent geometry, load or boundary descriptors, and reference physical fields;
- the deployment scenario involves extreme remeshing or physics regimes far outside the training distribution.

## Evaluated Problems

The manuscript evaluates GC-RIO on both scientific and engineering cases:

- **2D Darcy flow**
  - Local computational domains with complex internal geometry.
  - Pressure boundary condition inversion and pressure field reconstruction.
  - Used to verify basic operator-learning ability and risk-level consistency.

- **High-performance aircraft wing and fuselage local domains**
  - 3D local structural stress prediction under multiple loading conditions.
  - Tests prediction accuracy, risk ranking, and cross-resolution robustness.

- **Boom aircraft and commercial aircraft components**
  - Additional wing and fuselage domains from different aircraft platforms.
  - Used to evaluate cross-geometry generalization and engineering applicability.

The reported comparisons include DeepONet, FNO, and NORM under the same experimental environment. Evaluation metrics include ranking mean squared error, ranking Pearson correlation, score Pearson correlation, and stress/risk related field statistics.

## Repository Layout

The repository is organized by experimental case and baseline/operator family:

```text
case 1 2D Darcy/          2D Darcy-flow benchmark
case 2 3D Wing/           high-performance aircraft wing experiments
case 3 3D Fuselage/       high-performance aircraft fuselage experiments
case 4 B-1B轰炸机/        boom-aircraft wing/fuselage experiments
case 4 民航飞机/          commercial-aircraft wing/fuselage experiments
几何模型/                 geometry models and geometry preprocessing files
```

Within the case folders, representative model subdirectories include GC-FNO/GC-RIO experiment code and baseline implementations such as DeepONet, FNO, POD-DeepONet, and NORM. Common entry files include `train.py`, `predict.py`, `visualize.py`, `main.py`, and model-specific utility scripts.

## Expected Inputs and Outputs

A typical GC-RIO dataset contains:

- local geometry coordinates or mesh/point-cloud descriptions;
- local connectivity or neighborhood information when available;
- macroscopic boundary condition or load descriptors;
- reference physical fields from numerical simulation or experiment;
- optional engineering labels such as stress exceedance score or risk ranking.

The model output is a predicted physical field on the local domain, together with engineering-oriented quantities that can be used for risk assessment or design decision support.

## Typical Workflow

1. Prepare local-domain geometry and load/boundary descriptors.
2. Generate or load reference physical fields from finite-element or other high-fidelity solvers.
3. Build train, validation, and test splits by load case, resolution, and geometry.
4. Train GC-RIO and baseline neural operators under the same split.
5. Evaluate both field accuracy and engineering ranking consistency.
6. Apply the trained operator to unseen load cases, new resolutions, or related local geometries.

Representative experiment folders contain training, prediction, and visualization scripts. For example, GC-FNO/GC-RIO folders commonly provide `train.py`, `predict.py`, and `visualize.py`, while baseline folders often use `main.py` or model-specific scripts. Please run commands from the corresponding case/model directory so that relative data paths resolve correctly.

## Reproducibility Notes

The manuscript implementation uses PyTorch and was evaluated against DeepONet, FNO, and NORM. Experiments were reported on a workstation with 16 GB memory, Intel i5-14400F CPU, and NVIDIA RTX 4060 Ti 16 GB GPU. All methods were optimized with Adam under comparable settings, and results were averaged over repeated runs where reported.

## Practical Notes

- GC-RIO emphasizes transferable prediction and engineering decision consistency rather than only minimizing pointwise field error.
- The geometry-conditioned design is useful when training and deployment domains differ in shape, topology, or sampling resolution.
- The model introduces additional geometric encoding and conditioning modules, so training can be heavier than a lightweight fixed-domain surrogate.
- Future extensions may include more efficient training, additional physics priors, and broader industrial datasets.

## Citation

If this repository helps your research, please cite the corresponding manuscript:

```bibtex
@misc{liu2026gcrio,
  title  = {GC-RIO: A Geometry-Conditioned Resolution-Invariant Operator for Cross-Geometry Generalization on Complex Domains},
  author = {Liu, Yongbin and Wan, Yi and Xin, Qianqian and Liang, Xichang},
  year   = {2026},
  note   = {Manuscript}
}
```

## Contact

For questions about the method or dataset, please contact the corresponding authors listed in the manuscript:

- Yi Wan: wanyi@sdu.edu.cn
- Xichang Liang: liangxichang@sdu.edu.cn
