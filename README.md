# GC-RIO

<p align="center">
  <b>Geometry-Conditioned Resolution-Invariant Operator for Cross-Geometry Generalization on Complex Domains</b>
</p>

<p align="center">
  <a href="https://github.com/jaixlu/GC-RIO"><img alt="GitHub Repo" src="https://img.shields.io/badge/GitHub-GC--RIO-181717?logo=github"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.x-blue?logo=python">
  <img alt="PyTorch" src="https://img.shields.io/badge/Framework-PyTorch-ee4c2c?logo=pytorch">
  <img alt="Task" src="https://img.shields.io/badge/Task-Neural%20Operators-6f42c1">
  <img alt="Domain" src="https://img.shields.io/badge/Domain-Aerospace%20Structures-0f766e">
  <a href="./LICENSE"><img alt="License" src="https://img.shields.io/badge/License-See%20LICENSE-lightgrey"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> |
  <a href="#visual-teaser">Visual Teaser</a> |
  <a href="#highlights">Highlights</a> |
  <a href="#method">Method</a> |
  <a href="#repository-layout">Repository</a> |
  <a href="#getting-started">Getting Started</a> |
  <a href="#citation">Citation</a>
</p>

## Overview

**GC-RIO** is a geometry-conditioned and resolution-invariant neural operator framework for parameterized boundary value problems (BVPs) on complex local domains. It is designed for engineering scenarios where high-fidelity finite-element simulations are expensive, local geometries vary across components, and the final engineering objective is not only field reconstruction but also **risk-aware decision support**.

Unlike conventional neural operators that are usually trained on a fixed global domain or a regular grid, GC-RIO targets local engineering domains such as aircraft wing sections and fuselage frames. These domains are irregular, non-Euclidean, mesh-dependent, and often described by macroscopic boundary/load descriptors rather than full nodal boundary fields.

GC-RIO was evaluated on:

- a **2D Darcy-flow benchmark** with complex local domains;
- **3D high-performance aircraft wing and fuselage** local domains;
- **cross-platform aerospace structures**, including boom-aircraft and commercial-aircraft wing/fuselage components.

The framework compares against representative neural operators including **DeepONet**, **FNO**, and **NORM**, and evaluates both physical-field accuracy and engineering risk-ranking consistency.

## Visual Teaser

<p align="center">
  <img src="docs/figures/gc-rio-framework.jpg" alt="GC-RIO framework overview" width="96%">
</p>

<p align="center">
  <i>GC-RIO maps geometry and macroscopic boundary/load descriptors into a regularized latent space, learns a geometry-conditioned spectral operator, and projects the solution back to the original irregular physical domain for engineering decision support.</i>
</p>

## Why GC-RIO?

Practical engineering analysis is rarely a clean fixed-grid PDE benchmark. In aircraft structural design, local regions are repeatedly queried under different loads, mesh resolutions, and geometric configurations. This creates four coupled challenges:

| Challenge | Why it matters | GC-RIO response |
| --- | --- | --- |
| Complex local geometry | Wing/fuselage sections have irregular topology and nonuniform point distributions. | Graph-based geometry encoding and physical-domain pullback. |
| Resolution variation | Training and deployment meshes may differ. | Discretisation-invariant regularization and latent-space aggregation. |
| Cross-geometry generalization | New local domains are not identical to training sections. | Geometry-conditioned spectral kernels and contextual priors. |
| Engineering decision objective | Engineers care about risk ranking and exceedance behavior, not only average error. | Stress/risk priors and engineering-oriented ranking metrics. |

## Highlights

- **Geometry-conditioned neural operator**  
  Learns transferable solution operators across heterogeneous local domains by conditioning spectral computation on geometric context.

- **Resolution-invariant latent representation**  
  Regularizes irregular point-cloud/mesh data into a structured latent representation, reducing sensitivity to sampling and mesh resolution.

- **Complex-domain compatibility**  
  Uses graph-based geometric encoding and physical-domain pullback to support non-Euclidean local structural domains.

- **Engineering-aware prediction**  
  Couples physical-field reconstruction with stress exceedance statistics and risk-ranking consistency, moving neural operators from PDE solving toward decision support.

- **Broad validation path**  
  Validated from 2D Darcy flow to multiple 3D aerospace wing/fuselage cases across aircraft platforms.

## Method

GC-RIO contains six tightly connected components.

<p align="center">
  <img src="docs/figures/gc-rio-key-modules.jpg" alt="GC-RIO key modules" width="96%">
</p>

### 1. Domain-load functional embedding

The model jointly embeds local geometric information and macroscopic boundary/load functions. Graph-based neighborhood encoding captures local topology, while load descriptors are lifted into a compatible latent space.

### 2. Discretisation-invariant regularization projector

Irregular local-domain features are aggregated into a structured latent representation. This step reduces dependence on a single finite-dimensional discretization and enables joint training across different local domains.

### 3. Geometric contextual prior extraction

A learnable geometric knowledge base stores cross-domain geometric priors. During inference, the model retrieves a conditioning vector that describes the target local geometry.

### 4. Geometry-conditioned FNO

The spectral operator is modulated by the geometric conditioning vector. This allows the integration kernel to adapt to target geometry while preserving the efficiency of Fourier-style global mixing.

### 5. Physical-domain pullback

The regularized latent solution is decoded back to the original irregular physical domain through geometry-aware projection.

### 6. Engineering decision support

Predicted fields are evaluated with engineering risk metrics such as stress exceedance statistics, Rank MSE, Rank Pearson, and Score Pearson.

## Application Scenarios

GC-RIO is suitable for:

- fast surrogate modeling for parameterized BVPs on irregular local domains;
- aircraft wing/fuselage local stress-field prediction;
- pressure or stress field reconstruction under multiple boundary/load cases;
- cross-section analysis where geometry changes across local regions;
- multi-resolution inference without retraining for every mesh;
- inverse design, safety screening, and risk-priority ranking.

GC-RIO is less suitable when all data lie on a simple fixed regular grid, when only a single fixed geometry is needed, or when the deployment physics is far outside the training distribution.

## Experimental Coverage

<p align="center">
  <img src="docs/figures/gc-rio-wing-case.jpg" alt="GC-RIO high-performance aircraft wing case" width="90%">
</p>

| Case | Domain | Purpose |
| --- | --- | --- |
| Case 1 | 2D Darcy flow | Basic operator learning, pressure-field reconstruction, local-domain risk consistency. |
| Case 2 | High-performance aircraft wing | 3D stress/risk prediction under multiple loading conditions and resolutions. |
| Case 3 | High-performance aircraft fuselage | Generalization and risk-ranking stability on fuselage local domains. |
| Case 4 | Boom aircraft and commercial aircraft | Cross-platform wing/fuselage generalization on realistic engineering structures. |

Compared baselines include **DeepONet**, **POD-DeepONet**, **FNO**, and **NORM** depending on the case folder. The manuscript reports consistent advantages in prediction accuracy, cross-resolution robustness, and cross-geometry risk-ranking consistency.

## Repository Layout

```text
GC-RIO/
├── case 1 2D Darcy/          # 2D Darcy-flow benchmark
├── case 2 3D Wing/           # high-performance aircraft wing experiments
├── case 3 3D Fuselage/       # high-performance aircraft fuselage experiments
├── case 4 B-1B轰炸机/        # boom-aircraft wing/fuselage experiments
├── case 4 民航飞机/          # commercial-aircraft wing/fuselage experiments
├── 几何模型/                 # geometry models and preprocessing files
├── docs/figures/             # README figures extracted from the manuscript
├── LICENSE
└── README.md
```

Inside each case folder, model-specific subdirectories contain GC-RIO/GC-FNO code and baseline implementations. Common scripts include:

- `train.py` for training GC-RIO/GC-FNO variants;
- `predict.py` for inference with trained weights;
- `visualize.py` or `*_visulization_heatmeap.py` for visualization;
- `main.py` for FNO/NORM-style baselines;
- `deeponet.py` for DeepONet baselines;
- MATLAB data-transfer scripts under `Data/` for preprocessing.

Because many scripts use relative paths, run commands from the corresponding case/model directory.

## Getting Started

### 1. Clone

```bash
git clone https://github.com/jaixlu/GC-RIO.git
cd GC-RIO
```

### 2. Prepare environment

The code is Python/PyTorch based. A typical environment contains:

```bash
pip install torch numpy scipy pandas matplotlib scikit-learn
```

Some preprocessing scripts are written in MATLAB and are stored in the `Data/` folders.

### 3. Run a case

Select the case and model folder first. For example:

```bash
cd "case 2 3D Wing/01.GC-FNO/input_forceAndCoord"
python train.py
python predict.py
python visualize.py
```

Baseline folders use their own entry scripts, for example:

```bash
cd "case 2 3D Wing/04.FNO"
python main.py
python predict.py
```

Please inspect the selected folder before running, because data paths and saved checkpoints are organized per case.

## Data Format

A typical GC-RIO sample contains:

- local-domain coordinates or mesh/point-cloud data;
- local connectivity or neighborhood information when available;
- macroscopic boundary condition or load descriptors;
- reference pressure/stress fields from numerical simulation;
- optional engineering labels such as exceedance score or risk ranking.

The model predicts the physical field on the local domain and supports engineering-oriented post-processing.

## Evaluation Metrics

The project emphasizes both numerical accuracy and engineering decision consistency:

- field reconstruction error;
- ranking mean squared error;
- ranking Pearson correlation;
- score Pearson correlation;
- stress exceedance and high-risk-region behavior.

## Roadmap

- [x] Release experiment code and datasets for GC-RIO and baselines.
- [x] Provide case-wise scripts for Darcy, wing, fuselage, and cross-platform aircraft experiments.
- [x] Add visual README with framework and case figures.
- [ ] Add unified environment files and one-command reproducibility scripts.
- [ ] Add pretrained checkpoints and standardized benchmark splits.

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

