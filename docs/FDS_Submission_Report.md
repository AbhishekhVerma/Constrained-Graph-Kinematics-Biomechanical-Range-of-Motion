# Constrained Graph Kinematics: Biomechanical Range-of-Motion for Occluded Hand Gesture Telemetry

## 1. Introduction

### 1.1 Motivation and Problem Context

Estimating three-dimensional hand pose from a single camera is already hard in a well-lit lab. The skeleton has 21 landmarks linked by 20 rigid bones across five fingers. Those bones move through 27 degrees of freedom: six for global wrist pose, plus 21 internal articulations across the carpometacarpal (CMC), metacarpophalangeal (MCP), proximal interphalangeal (PIP), and distal interphalangeal (DIP) joints. Take a standard tracker out of the lab and put it in an operating room, a cleanroom bay, or a teleoperation rig, and two real-world problems break it almost immediately.

Hand-held tools cause the worst damage. When a surgeon or technician grabs a scalpel, needle driver, surgical forceps, or power drill, the instrument sits directly between the camera and the fingers. Joints do not vanish one by one at random. Whole distal chains disappear from the fingertip back to the knuckle, wiping out 30% to 70% of the 21 landmarks in a single frame.

Sterile latex and nitrile gloves compound the problem. Smooth rubber hides skin pores, knuckle creases, and fingernail edges that vision backbones look for. Bright overhead surgical lights bounce hard specular glare off that glossy surface. We saw this happen firsthand during live webcam and iPhone Continuity Camera runs with real protective gloves: raw MediaPipe Hands keypoints started jumping wildly around the fingertips as soon as glare hit the rubber. Tight elastomeric material also fights full flexion. It nudges curled fingers slightly back toward a neutral, half-open mold shape.

Lightweight on-device trackers like MediaPipe Hands [14] predict 21 three-dimensional Cartesian coordinates directly in $\mathbb{R}^{21 \times 3}$. Without a rigid skeletal chain linking those points, hidden fingers break fast. Masked fingertips collapse back toward the palm or drift far past their parent knuckles (15 to 27 mm of raw bone-length distortion), PIP and DIP hinges flip backward into dorsal hyperextension, and single-frame inference turns brief glare spikes into heavy second-order acceleration jitter.

### 1.2 Related Work and Research Gap (2019–2026)

Most modern 3D hand benchmarks start from the parametric MANO surface model [13]. FreiHAND [1] popularized Mean Per-Joint Position Error (MPJPE) and Procrustes-Aligned MPJPE (PA-MPJPE) across 32,560 markerless 3D poses captured inside a multi-camera dome. Later datasets pushed occlusion much harder. HO-3D [2] and DexYCB [3] added rigid YCB grasp objects, InterHand2.6M [4] focused on severe two-hand self-occlusion, and clinical studies like POV-Surgery [17] plus multi-view operating-room trackers [23] examined gloved surgical tool use through fine-tuned RGB mesh transformers or multi-camera triangulation.

Graph networks are a natural fit for hand skeletons. HandGCN [5], HOPE-Net [6], Pose2Mesh [7], and MobRecon [15] run spectral, adaptive, or spiral graph convolutions directly over joints or mesh vertices. Even so, their output heads still regress unconstrained 3D coordinates. Once visual evidence disappears, occluded bones still stretch or shrink by 1.85 to 4.80 mm. Attention-based models like HandOccNet [8], METRO [9], and Deformer [16] propagate context across image patches or adjacent video frames to fill in hidden joints, and volumetric heatmap methods like MeTRAbs [10] handle truncated limbs in metric space at steep memory cost. Large foundation models push accuracy even further on HO-3D and FreiHAND: HaMeR [18] uses 632M parameters, Hamba [20] uses 92M parameters with graph-guided Mamba blocks, and WiLoR [21] uses 110M parameters. None of these come close to sub-2 ms edge execution. Even a compressed variant like Fast-HaMeR [22] needs roughly 42M parameters and 29 ms per frame on a desktop GPU.

Adding anatomical priors helps, up to a point. Spurr et al. [11] and KNOWN-Hand [19] penalize bone-length drift and bad joint angles during training. Because those penalties act only as soft loss terms on free-floating coordinates, heavy test-time occlusion can still overpower them and bend fingers backward. On the rotation side, Zhou et al. [12] proved topologically that every rotation format in four or fewer dimensions (Euler angles and unit quaternions) suffers from discontinuities; they proposed continuous 6D vectors mapped onto $\text{SO}(3)$ via Gram-Schmidt orthogonalization. Most recently, IK-GAT [24] combined a 374K-parameter Graph Attention Network with 6D rotations and forward kinematics for full-body motion-capture avatars. That setup still assumes clean mocap markers without occlusion key gating, skips hard orthopedic joint clamping, and leaves graph attention running at inference time.

Table 1 summarizes how our pipeline compares against published 2019–2026 methods.

| Method / Architecture | Venue | Output Representation & Constraints | MPJPE (mm) $\downarrow$ | PA-MPJPE (mm) $\downarrow$ | Bone Error (mm) $\downarrow$ | Bio-Valid (%) $\uparrow$ | Params / Size $\downarrow$ | Latency / FPS $\uparrow$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| HandGCN [5] | CVPR 2019 | Spectral GCN (3D vertices, soft loss) | 13.9–18.2 | 9.8–11.2 | 3.40 | 78.5% | 18.50M / 74 MB | 28.0 ms / 35 FPS (GPU) |
| HOPE-Net [6] | CVPR 2020 | Adaptive GCN (3D coords) | 26.8 (HO-3D) | 11.0 (HO-3D) | 4.80 | 71.0% | 25.20M / 96 MB | 16.5 ms / 60 FPS (GPU) |
| Spurr et al. [11] | ECCV 2020 | CNN + 3D coords (soft RoM loss) | 22.4 (HO-3D) | 9.9 (HO-3D) | 1.90 | 91.4% | 23.60M / 90 MB | 15.0 ms / 66 FPS (GPU) |
| MediaPipe Hands [14] | CVPRW 2020 | Mobile CNN (unconstrained 3D) | 19.5–28.4* | 11.4–16.2* | 6.20 | 64.8% | 1.50M / 5.5 MB | 4.50 ms / 220 FPS (CPU) |
| MobRecon [15] | CVPR 2022 | Spiral DSConv (3D mesh vertices) | 18.9 (HO-3D) | 9.2 (HO-3D) | 1.85 | 86.0% | 5.20M / 21 MB | 12.0 ms / 83 FPS (Mobile) |
| HandOccNet [8] | CVPR 2022 | FIT/SET Transformers + MANO | 24.0 (HO-3D) | 9.1 (HO-3D) | 0.80 | 94.2% | 37.20M / 142 MB | 33.5 ms / 30 FPS (GPU) |
| HaMeR [18] | CVPR 2024 | ViT-H + unconstrained 6D MANO | 16.5 (HO-3D) | 7.7 (HO-3D) | 0.00$\dagger$ | 92.8% | 632.0M / 2.5 GB | 55.0 ms / 18 FPS (GPU) |
| KNOWN-Hand [19] | ECCV 2024 | CNN/ViT + soft prior losses | 19.8 (HO-3D) | 8.9 (HO-3D) | 1.15 | 93.5% | 28.40M / 112 MB | 22.0 ms / 45 FPS (GPU) |
| Hamba [20] | NeurIPS 2024 | Graph Bi-Scan Mamba + MANO | 16.1 (HO-3D) | 7.5 (HO-3D) | 0.00$\dagger$ | 93.1% | 92.00M / 365 MB | 24.0 ms / 42 FPS (GPU) |
| WiLoR [21] | CVPR 2025 | CNN detector + ViT MANO | 15.8 (HO-3D) | 7.4 (HO-3D) | 0.00$\dagger$ | 93.0% | 110.0M / 440 MB | 18.0 ms / 55 FPS (GPU) |
| Fast-HaMeR [22] | VISAPP 2026 | ViT-to-MobileViT distilled MANO | 18.2 (FreiHAND) | 8.1 (FreiHAND) | 0.00$\dagger$ | 91.8% | 42.00M / 168 MB | 29.0 ms / 34 FPS (GPU) |
| IK-GAT [24] | SCA 2026 | Skeletal GAT + 6D FK (no RoM clamp) | — (Mocap) | — (Mocap) | 0.00$\dagger$ | 88.4% | 0.374M / 1.5 MB | 1.54 ms / 650 FPS (CPU) |
| `UnconstrainedStudentMLP` | Ours (Ablation) | Direct $\mathbb{R}^{21 \times 3}$ MLP (MSE, no FK) | 9.95 | 8.18 | 2.3052 | 29.95% | 0.0785M / 0.30 MB | 1.82 ms ($T=1$) / 550 FPS (CPU) |
| `SpatialOnlyGAE` | Ours (Ablation) | 3-Layer GAT + 6D FK (no GRU) | 8.41 | 6.84 | $\le 2.3\times 10^{-5}$ | 100.0% | 0.4617M / 1.77 MB | 6.16 ms ($T=8$) / 162 win/s (CPU) |
| **`Teacher ST-GAE`** | **Ours (Teacher)** | **3-Layer GAT + Bi-GRU + Hard FK** | **6.51** | **5.00** | **$\le 2.3\times 10^{-5}$** | **100.0%** | **0.5202M / 1.99 MB** | **5.04 ms ($T=1$) / 198 FPS (MPS)** |
| **`StudentKinematicMLP`** | **Ours (Student)** | **Distilled MLP + 6D Hard FK** | **7.04** | **5.50** | **$\le 1.9\times 10^{-5}$** | **100.0%** | **0.0784M / 0.30 MB** | **1.24 ms ($T=1$) / 805 FPS (CoreML)** |

*Table 1: Comparison of published 2019–2026 hand pose estimators against our telemetry refinement baselines and final models. Literature rows reflect monocular RGB benchmarks on HO-3D or FreiHAND (`*` indicates MediaPipe Hands evaluated under hand-object occlusion; `†` indicates parametric MANO/skeletal FK preserving fixed template lengths without hard angular RoM clamping; literature Bio-Valid and Bone Error entries combine published figures with reference estimates where papers omit strict orthopedic validity audits). Because RGB image estimators and our 3D-keypoint refinement module take different input modalities, MPJPE values are shown for architectural context and not as an apples-to-apples image benchmark. Our rows report exact held-out test metrics at 50% surgical tool occlusion and synthetic glove degradation (`results/metrics_summary.json`).*

### 1.3 Novelty and Technical Contributions

We did not design this system to replace heavy RGB mesh backbones. It sits downstream as a fast 3D kinematic refinement layer, cleaning up noisy or half-occluded keypoint streams coming out of lightweight detectors like MediaPipe Hands. Four core design choices separate our pipeline from the 2022–2026 methods reviewed above.

Start with the rotation output layer. Predicting rotations in continuous 6D space avoids gimbal lock and quaternion sign-flip jumps, yet raw 6D vectors cannot directly enforce axis-specific human hinge limits (such as stopping a PIP joint from bending past $0^\circ$). To resolve that tension, we built an in-network round-trip projection: $\mathbb{R}^6 \to \text{SO}(3)$ via Gram-Schmidt, out into local anatomical Euler angles for smooth $\tanh$ orthopedic clamping, and straight back to $\text{SO}(3)$ through $\mathbf{R}_z \mathbf{R}_y \mathbf{R}_x$ before Forward Kinematics. Training stays continuous, and test-time outputs stay locked inside human anatomy.

During early training, angle extraction encountered a severe gradient singularity. Recovering angles from rotation matrices with $\arccos(c)$ sends the derivative $-1/\sqrt{1-c^2}$ to $-\infty$ the moment a finger goes straight ($c \to 1^-$), and because eight PIP and DIP hinges sit right at $0^\circ$ during open-palm poses, standard $\arccos$ throws `NaN` gradients right away. Whenever $c > 0.9995$ ($|\theta| < 1.81^\circ$), we switch to a $C^1$-matched cubic Taylor surrogate $\theta = s(1 + (1-c)/3)$. The local gradient stays pinned at $1.0$.

Handling missing inputs inside Graph Attention needed equal care. Zero-filling occluded joints drops hidden fingertips right onto $(0,0,0)$ at the wrist. Our Teacher pairs canonical rest-pose imputation ($\bar{\mathbf{x}}_j^{\text{rest}}$) with a learnable per-head visibility key penalty $-\gamma_h(1 - m_{t,j})$. Hidden fingertips still act as active queries that pull kinematic context from visible parent knuckles, yet they are muted as keys so bad coordinates never corrupt visible neighbors.

Our 520,189-parameter Spatio-Temporal Graph Autoencoder is still too slow for tight edge budgets. Co-manifold Graph-to-MLP knowledge distillation solves that bottleneck by compressing the Teacher into a 78,398-parameter pure-MLP Student (`StudentKinematicMLP`) that drops every graph attention matrix and recurrent GRU cell at inference time yet keeps the exact same hard 6D $\text{SO}(3)$ + $\tanh$ RoM + Forward Kinematics head. Compute drops $137.3\times$ (down to 163.4 KFLOPs per frame). The exported 433.2 KB ONNX Opset 17 file runs in 1.242 ms on Apple Silicon.

### 1.4 Project Objectives

To test these choices cleanly and reproducibly, we targeted five goals:

1. Construct a zero-leakage 80/20 hybrid corpus combining all 32,560 real 3D hand poses from `FreiHAND_pub_v2` [1] with six procedural surgical and industrial gestures. Apply 30%, 50%, and 70% contiguous tool occlusion plus synthetic glove degradation across the benchmark.
2. Build an ONNX-compatible differentiable kinematics module (`rot6d_to_matrix`, `BiomechanicalRoMClamper`, `DifferentiableFK`) paired with a vectorized NumPy `EdgeFK` engine. Within-subject temporal bone drift must stay at the floating-point rounding floor, and all outputs must obey clinical joint bounds.
3. Train a mask-aware `SpatioTemporalGAE` Teacher combining 3-layer, 4-head Graph Attention with a Bidirectional GRU over $T=8$ windows. Compare it directly against a frame-independent `SpatialOnlyGAE` ablation to isolate the value of temporal context.
4. Distill the frozen Teacher into `StudentKinematicMLP` under a five-term rotational, geodesic, positional, and temporal objective, then benchmark it head-to-head against a capacity-matched direct-XYZ MLP baseline (`UnconstrainedStudentMLP`).
5. Export the Student to ONNX Opset 17 and profile real latency on Apple Silicon MacBook Air (`CoreML`/`MPS`) and Windows x86_64 CPU. Quantify cross-subject bone-length residuals across all 32,560 raw un-harmonized FreiHAND captures, and verify live webcam plus iPhone Continuity Camera tracking on bare and gloved hands.

---

## 2. System Architecture, Block Diagram, and Algorithms

### 2.1 End-to-End System Block Diagram

Figure 1 maps out the full codebase across four connected stages. Data enters through Stage 1, which pulls FreiHAND and MANO motion clips, adds synthetic glove physics plus cylindrical tool clipping, and packs everything into 4D normalized tensors. Offline training happens in Stage 2 for the `SpatioTemporalGAE` Teacher and its `SpatialOnlyGAE` ablation. From there, Stage 3 distills the Teacher's kinematics into `StudentKinematicMLP` alongside the unconstrained direct-XYZ baseline. Every model (and every runtime backend: PyTorch, ONNX Runtime, and bare-metal NumPy `EdgeFK`) shares the same Stage 4 output head for 6D $\text{SO}(3)$ orthogonalization, $\tanh$ RoM clamping, and hierarchical Forward Kinematics.

![Figure 1: End-to-End Constrained Graph Kinematics System Block Diagram (note: Box 1A lists the 4,800-sequence multi-seed pool across seeds 42, 72, 92, and 112; primary 80/20 evaluation uses the 1,200-sequence base corpus expanded to 3,600 multi-rate windows)](../results/figures/fig0_block_diagram.png)

### 2.2 Hybrid Dataset Pipeline and Physical Domain Adaptation

We represent the hand skeleton as a directed graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ rooted at the wrist ($j = 0$). Five finger chains branch outward from that root: Thumb $(0 \to 1 \to 2 \to 3 \to 4)$, Index $(0 \to 5 \to 6 \to 7 \to 8)$, Middle $(0 \to 9 \to 10 \to 11 \to 12)$, Ring $(0 \to 13 \to 14 \to 15 \to 16)$, and Pinky $(0 \to 17 \to 18 \to 19 \to 20)$. Every script in the repo enforces the same parent array: `PARENT_INDICES = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]`. For message passing, the edge set $\mathcal{E}$ includes all 20 parent-child bones, 4 palmar arch links $\{(1,5), (5,9), (9,13), (13,17)\}$ tying adjacent knuckles together, and 21 self-loops.

In `data/dataset_ingestion.py`, we stream `training_xyz.json` (32,560 real 3D hand poses, 43.15 MB stored at `data/raw/freihand_xyz.json`) from `FreiHAND_pub_v2` [1]. Because FreiHAND only stores isolated single frames, we build smooth motion clips by pairing each sampled anchor pose with an anatomical neighbor whose root-mean-square joint separation sits between 12 mm and 45 mm. Cosine ease-in/ease-out interpolation then spans $T=8$ frames between the two poses. Closed-form Rodrigues inverse kinematics (`positions_to_rot6d`) converts each frame to local 6D rotations, clamps them inside clinical joint limits, and projects the hand onto `CANONICAL_BONE_LENGTHS_MM`. We mix these real-anchored sequences 50/50 with six procedural surgical and industrial gestures: *Scalpel Pinch*, *Needle Driver Rotation*, *Power Drill Grip*, *Finger Flexion Waves*, *Precision Opposition*, and *Flat Palpation*.

Before tensors reach any model, two domain-adaptation modules in `data/transforms.py` inject clinical sensor artifacts.

`SyntheticGloveTransform` reproduces passive elastomeric tension and surface glare. Tight latex or nitrile rubber resists deep finger curl. We approximate that pull by blending each bone's unit direction $\hat{\mathbf{d}}_{t,j}$ toward its neutral rest direction $\hat{\mathbf{u}}_j^{\text{rest}}$ with stiffness weight $\alpha_{\text{stiff}} = 0.12$, then re-normalizing onto the unit sphere:

$$\tilde{\mathbf{d}}_{t,j} = \frac{(1 - \alpha_{\text{stiff}})\hat{\mathbf{d}}_{t,j} + \alpha_{\text{stiff}}\hat{\mathbf{u}}_j^{\text{rest}}}{\left\|(1 - \alpha_{\text{stiff}})\hat{\mathbf{d}}_{t,j} + \alpha_{\text{stiff}}\hat{\mathbf{u}}_j^{\text{rest}}\right\|_2}, \qquad \tilde{\mathbf{P}}_{t,j} = \tilde{\mathbf{P}}_{t,p(j)} + L_j \tilde{\mathbf{d}}_{t,j} \tag{1}$$

Glossy glove surfaces also produce temporally correlated jitter. We simulate it with a stationary first-order autoregressive process $\text{AR}(1)$ using persistence $\rho = 0.65$ and per-joint scale $\sigma_j = 4.5\text{ mm}$ ($5.625\text{ mm}$ on DIP joints, $0\text{ mm}$ at the wrist anchor). On the five distal fingertips $\mathcal{V}_{\text{tip}} = \{4, 8, 12, 16, 20\}$, Bernoulli specular glare spikes ($p_{\text{spike}} = 0.20$, $\sigma_{\text{spike}} = 12.0\text{ mm}$) mimic sudden overhead lamp reflections:

$$\boldsymbol{\epsilon}_{t,j} = \rho \boldsymbol{\epsilon}_{t-1,j} + \sqrt{1 - \rho^2}\,\mathbf{z}_{t,j}, \qquad \mathbf{z}_{t,j} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_3) \tag{2}$$

$$\mathbf{P}_{t,j}^{\text{gloved}} = \tilde{\mathbf{P}}_{t,j} + \sigma_j \boldsymbol{\epsilon}_{t,j} + \mathbb{I}(j \in \mathcal{V}_{\text{tip}})\,b_{t,j}\,\boldsymbol{\xi}_{t,j}, \qquad b_{t,j} \sim \text{Bernoulli}(0.20), \quad \boldsymbol{\xi}_{t,j} \sim \mathcal{N}(\mathbf{0}, 12.0^2 \mathbf{I}_3) \tag{3}$$

The $\sqrt{1 - \rho^2} \approx 0.7599$ factor keeps unconditional noise variance fixed at $1.0$ across every time step. Without it, jitter variance would drift over the clip.

`SyntheticOcclusionTransform` places a virtual cylindrical tool (radius $R_{\text{cyl}} = 28.0\text{ mm}$, half-length $45.0\text{ mm}$, unit axis $\hat{\mathbf{u}}_{\text{tool}}$) with moving center $\mathbf{c}_t$ sweeping across the distal hand centroid over $T=8$ frames. From the relative offset $\mathbf{r}_{t,j} = \mathbf{P}_{t,j}^{\text{gloved}} - \mathbf{c}_t$, we compute axial distance $d_{\parallel}(t,j) = |\mathbf{r}_{t,j} \cdot \hat{\mathbf{u}}_{\text{tool}}|$, radial distance $d_{\perp}(t,j) = \|\mathbf{r}_{t,j} - (\mathbf{r}_{t,j} \cdot \hat{\mathbf{u}}_{\text{tool}})\hat{\mathbf{u}}_{\text{tool}}\|_2$, and clamped camera-ray depth offset $d_z(t,j) = \max(0, r_{t,j,z})$ to form a volumetric score:

$$d_{t,j}^{\text{vol}} = d_{\perp}(t,j) + 0.25\max\!\left(0,\, d_{\parallel}(t,j) - 45.0\right) - 0.20\,d_z(t,j) - R_{\text{cyl}} \tag{4}$$

Real instruments obscure fingertips long before they hide knuckles ($\text{TIP} \to \text{DIP} \to \text{PIP} \to \text{MCP}$). To mirror that pattern, each finger $f$ gets a mean distal proximity $\bar{d}_{t,f}$ averaged across its three outer joints (`TIP`, `DIP`, and `PIP`). Every joint at distal rank $r \in \{0, 1, 2, 3\}$ then receives priority $s_{t,j} = \bar{d}_{t,f} + 0.35\,d_{t,j}^{\text{vol}} + 6.0\,r$; the wrist stays permanently unmasked at $s_{t,0} = +10^9$. For a target occlusion tier $\eta \in \{0.30, 0.50, 0.70\}$, we mask the $k_{\text{mask}} = \text{round}(21\eta)$ lowest-scoring joints ($6$, $10$, or $15$ landmarks) by setting $m_{t,j} = 0$ and zeroing their coordinates. All visible points are then wrist-centered and divided by $S_{\text{palm}} = 100.0\text{ mm}$ to pack the network input tensor $\mathbf{X} \in \mathbb{R}^{B \times T \times 21 \times 4}$ with channels $[x_{\text{norm}}, y_{\text{norm}}, z_{\text{norm}}, m]$.

### 2.3 Continuous 6D Rotations, Smooth RoM Clamping, and Forward Kinematics

Every kinematic operator in `models/kinematics.py` uses pure PyTorch tensor ops. No custom C++ extensions sit inside the forward graph, so the whole chain exports cleanly to ONNX Opset 17.

In `rot6d_to_matrix`, each joint predicts six unconstrained scalars $\mathbf{d}_j = [\mathbf{a}_{j,1}, \mathbf{a}_{j,2}] \in \mathbb{R}^6$, following Zhou et al. [12]. Gram-Schmidt orthogonalization turns those six numbers into a valid right-handed rotation matrix $\mathbf{R}_j \in \text{SO}(3)$ where $\mathbf{R}_j^\top \mathbf{R}_j = \mathbf{I}_3$ and $\det(\mathbf{R}_j) = +1$:

$$\mathbf{b}_{j,1} = \frac{\mathbf{a}_{j,1}}{\|\mathbf{a}_{j,1}\|_2}, \qquad \mathbf{u}_{j,2} = \mathbf{a}_{j,2} - (\mathbf{b}_{j,1} \cdot \mathbf{a}_{j,2})\mathbf{b}_{j,1}, \qquad \mathbf{b}_{j,2} = \frac{\mathbf{u}_{j,2}}{\|\mathbf{u}_{j,2}\|_2}, \qquad \mathbf{b}_{j,3} = \mathbf{b}_{j,1} \times \mathbf{b}_{j,2} \tag{5}$$

Near-zero or collinear vectors ($\|\mathbf{a}_{j,1}\|_2 < 10^{-6}$) are caught by `torch.where` guards and fall back to canonical basis axes.

From there, `BiomechanicalRoMClamper` enforces anatomical angle bounds. Given $\mathbf{R}_j = \mathbf{R}_z(\theta_{j,z})\mathbf{R}_y(\theta_{j,y})\mathbf{R}_x(\theta_{j,x})$, axial twist is $\theta_{j,y} = \arcsin(\text{clamp}(-R_{j,20}, -1+\epsilon, 1-\epsilon))$. Flexion $\theta_{j,x}$ and abduction $\theta_{j,z}$ are extracted from the corresponding rotation-matrix entries ($(R_{j,21}, R_{j,22})$ for $\theta_{j,x}$ and $(R_{j,10}, R_{j,00})$ for $\theta_{j,z}$), normalized by $\sqrt{s^2 + c^2} + \epsilon$ into unit pairs $(s, c)$ inside `_safe_angle_from_sin_cos`:

$$\theta(s, c) = \begin{cases} s\left(1 + \frac{1 - c}{3}\right), & \text{if } c > 0.9995 \;\;(|\theta| < 1.81^\circ) \\ \text{sign}(s)\,\arccos\!\left(\text{clamp}(c, -0.99999, 0.99999)\right), & \text{otherwise} \end{cases} \tag{6}$$

We use the non-zero sign convention $\text{sign}(0) := +1$ so $(s=0, c=-1)$ maps cleanly to $+\pi$. Below $1.81^\circ$, the Taylor branch avoids the $-1/\sqrt{1-c^2}$ gradient blow-up of $\arccos(c)$ on straight fingers and holds the derivative at $1.0$. Every angle vector $\boldsymbol{\theta}_j$ then passes through a smooth hyperbolic tangent with temperature $\tau = 1.0$ and $\epsilon = 10^{-6}$ to map strictly inside the AAOS clinical orthopedic intervals [25] $[\boldsymbol{\theta}_j^{\min}, \boldsymbol{\theta}_j^{\max}]$ (Table 2):

$$\boldsymbol{\mu}_j = \frac{\boldsymbol{\theta}_j^{\min} + \boldsymbol{\theta}_j^{\max}}{2}, \qquad \boldsymbol{\Delta}_j = \frac{\boldsymbol{\theta}_j^{\max} - \boldsymbol{\theta}_j^{\min}}{2}, \qquad \boldsymbol{\theta}_j^{\text{clamp}} = \boldsymbol{\mu}_j + \boldsymbol{\Delta}_j \odot \tanh\!\left(\frac{\boldsymbol{\theta}_j - \boldsymbol{\mu}_j}{\boldsymbol{\Delta}_j \cdot \tau + \epsilon}\right) \tag{7}$$

Plain `min/max` clipping is a bad choice here. Once a predicted angle wanders outside its valid interval, the gradient drops to zero and training stalls. The $\tanh$ map avoids dead gradients: slopes stay positive across the real line, yet outputs stay strictly inside $(\boldsymbol{\theta}_j^{\min}, \boldsymbol{\theta}_j^{\max})$. Recomposing $\mathbf{R}_j^{\text{local}} = \mathbf{R}_z(\theta_{j,z}^{\text{clamp}})\mathbf{R}_y(\theta_{j,y}^{\text{clamp}})\mathbf{R}_x(\theta_{j,x}^{\text{clamp}})$ brings the clamped angles back into $\text{SO}(3)$.

| Anatomical Joint Group (FK Bone Slot $j$) | Slot Indices $j$ | Flexion / Extension ($r_x$) | Axial Twist ($r_y$) | Abduction / Adduction ($r_z$) | Mechanical Constraint |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Wrist Root | $0$ | $[-40^\circ, +40^\circ]$ | $[-45^\circ, +45^\circ]$ | $[-25^\circ, +25^\circ]$ | Global orientation |
| Thumb Ray (outer envelope across CMC / MCP / IP) | $1, 2, 3, 4$ | $[-15^\circ, +80^\circ]$ (slot 3: $[0^\circ, 60^\circ]$) | $[-15^\circ, +35^\circ]$ | $[-45^\circ, +25^\circ]$ | Saddle circumduction & IP hinge |
| Rigid Palm Metacarpals (Index / Middle) | $5, 9$ | $[-2^\circ, +2^\circ]$ | $[-2^\circ, +2^\circ]$ | $[-2^\circ, +2^\circ]$ | Rigid carpal arch |
| Cupping Palm Metacarpals (Ring / Pinky) | $13, 17$ | $[0^\circ, +10^\circ]$ | $[-3^\circ, +3^\circ]$ | $[-4^\circ, +4^\circ]$ | Slight palmar cupping |
| Proximal Phalanx Slots (driven by MCP knuckles) | $6, 10, 14, 18$ | $[-15^\circ, +90^\circ]$ | $[-5^\circ, +5^\circ]$ | $[-20^\circ, +20^\circ]$ | Condyloid 2-DoF |
| **Middle Phalanx Slots (driven by PIP hinges)** | $7, 11, 15, 19$ | **$[0^\circ, +110^\circ]$** | $[-2^\circ, +2^\circ]$ | $[-2^\circ, +2^\circ]$ | **Pure hinge, zero hyperextension** |
| **Distal Phalanx Slots (driven by DIP hinges)** | $8, 12, 16, 20$ | **$[0^\circ, +80^\circ]$** | $[-2^\circ, +2^\circ]$ | $[-2^\circ, +2^\circ]$ | **Pure hinge, zero hyperextension** |

*Table 2: Orthopedic joint Range-of-Motion limits enforced inside `BiomechanicalRoMClamper` (`models/kinematics.py`, `data/dataset_ingestion.py`). In Eq. (8), rotation slot $j$ actuates bone segment $p(j) \to j$ about parent joint $p(j)$; Thumb values show the outer envelope across slots $1$–$4$ (slot 4 IP hinge is $[-10^\circ, +80^\circ]$ flexion, $[-2^\circ, +2^\circ]$ twist/abduction).*

Once local rotations are clamped, `DifferentiableFK` (and its bare-metal NumPy twin `EdgeFK`) walks the tree for $j = 1, \dots, 20$ from the anchored wrist $\mathbf{P}_0 = \mathbf{0}$, $\mathbf{R}_0^{\text{global}} = \mathbf{R}_0^{\text{local}}$ with canonical rest bone vectors $\mathbf{v}_j^{\text{rest}} = L_j \hat{\mathbf{u}}_j^{\text{rest}}$:

$$\mathbf{R}_j^{\text{global}} = \mathbf{R}_{p(j)}^{\text{global}} \mathbf{R}_j^{\text{local}}, \qquad \mathbf{P}_j = \mathbf{P}_{p(j)} + \mathbf{R}_j^{\text{global}} \mathbf{v}_j^{\text{rest}} \tag{8}$$

Orthogonal matrices preserve Euclidean norms ($(\mathbf{R}_j^{\text{global}})^\top \mathbf{R}_j^{\text{global}} = \mathbf{I}_3$), so every output bone satisfies $\|\mathbf{P}_j - \mathbf{P}_{p(j)}\|_2 = \|\mathbf{R}_j^{\text{global}} \mathbf{v}_j^{\text{rest}}\|_2 = \|\mathbf{v}_j^{\text{rest}}\|_2 = L_j$ up to floating-point rounding. Real users do not share one hand size, of course. For live tracking, `estimate_palm_scale_factor` and `calibrate_bone_lengths` measure observed metacarpal palm lengths (`Wrist` to `Index`/`Middle MCP`) and scale $\mathbf{v}_j^{\text{rest}}$ before traversal.

### 2.4 Mask-Aware Spatio-Temporal Graph Autoencoder Teacher

Reconstructing whole missing fingers under up to 70% occlusion requires both spatial and temporal reasoning. `SpatioTemporalGAE` (`models/teacher_st_gae.py`, 520,189 parameters, 1.99 MB FP32) handles this by coupling graph attention with bidirectional recurrence. Before anything enters the graph layers, masked joints ($m_{t,j}=0$) receive palm-normalized rest coordinates $\bar{\mathbf{x}}_j^{\text{rest}}$ so hidden nodes do not snap to $(0,0,0)$ at the wrist:

$$\mathbf{x}_{t,j}^{\text{imp}} = m_{t,j}\tilde{\mathbf{x}}_{t,j} + (1 - m_{t,j})\bar{\mathbf{x}}_j^{\text{rest}}, \qquad \mathbf{f}_{t,j}^{\text{in}} = \left[\mathbf{x}_{t,j}^{\text{imp}} \,\|\, m_{t,j} \,\|\, m_{t,j}(\tilde{\mathbf{x}}_{t,j} - \bar{\mathbf{x}}_j^{\text{rest}})\right] \in \mathbb{R}^7 \tag{9}$$

A linear layer projects $\mathbf{f}_{t,j}^{\text{in}}$ up to 128 channels and adds two context terms: a learnable joint-identity embedding $\mathbf{e}_j^{\text{joint}} \in \mathbb{R}^{128}$ and a global hand posture skip vector $\mathbf{h}_t^{\text{pose}} = \text{SiLU}(\text{LN}(\mathbf{W}_{\text{pose}}\,\text{vec}(\mathbf{x}_t^{\text{imp}}, \mathbf{m}_t))) \in \mathbb{R}^{128}$ projected from the flattened 84-dimensional frame input:

$$\mathbf{h}_{t,j}^{(0)} = \text{GELU}\!\left(\text{LN}(\mathbf{W}_{\text{in}}\mathbf{f}_{t,j}^{\text{in}} + \mathbf{b}_{\text{in}})\right) + \mathbf{e}_j^{\text{joint}} + \mathbf{h}_t^{\text{pose}} \tag{10}$$

Three stacked `MultiHeadGraphAttentionLayer` blocks ($H = 4$ heads, $d_h = 32$, building on GAT/GATv2 [26]) pass messages strictly across topological neighbors ($A_{i,j} = 1$). Inside each head, hybrid scaled dot-product and GATv2 logits combine a learnable edge bias $B_{h,i,j}$ with a visibility key penalty $-\gamma_h(1 - m_{t,j})$, where $\gamma_h$ starts at $1.5$:

$$e_{t,i,j}^{(h)} = \frac{\mathbf{q}_{t,i}^{(h)} \cdot \mathbf{k}_{t,j}^{(h)}}{\sqrt{d_h}} + 0.25\,\text{LeakyReLU}_{0.2}\!\left(\mathbf{a}_{\text{src}}^{(h)} \cdot \mathbf{q}_{t,i}^{(h)} + \mathbf{a}_{\text{dst}}^{(h)} \cdot \mathbf{k}_{t,j}^{(h)}\right) + B_{h,i,j} - \gamma_h(1 - m_{t,j}) \tag{11}$$

Softmax over $A_{i,j}=1$ lets occluded distal joints attend strongly to visible parents and suppresses occluded keys. Alongside the three spatial GAT blocks, a separate temporal branch processes the frame-level posture stream $\mathbf{h}_t^{\text{pose}}$ over the $T=8$ window. It chains a depthwise 1D convolution ($\text{kernel\_size}=3$), a Bidirectional GRU (hidden size 64 per direction, 128 total), and two residual MLP blocks to smooth motion and damp out 12 mm specular spikes. Spatial node states and temporal posture vectors then merge inside a whole-hand rotation head plus a gated per-node GAT refinement head, feeding raw 6D rotations into `BiomechanicalRoMClamper` and `DifferentiableFK`. Because training ran on CPU hardware, `training/train_teacher.py` uses an alternating schedule (Algorithm 1): each epoch sweeps all 2,880 windows through the fast temporal-kinematic residual pathway (`forward_fast_kinematics`) and then performs end-to-end 3-layer GAT plus Bi-GRU gradient steps on two randomly shuffled 96-window mini-batches to keep wall-clock time tractable while training both pathways jointly. To measure how much the temporal branch buys us, we also trained a 461,693-parameter `SpatialOnlyGAE` ablation with the 1D convolution and Bi-GRU stripped out.

### 2.5 Physics-Informed Knowledge Distillation into the Edge Student

At 22.43 MFLOPs per frame (29.34 ms per 8-frame window on an x86 CPU), the Teacher is too slow for tight embedded budgets. Using Teacher-Student knowledge distillation [27], we built `StudentKinematicMLP` (`models/student_models.py`, 78,398 parameters, 0.30 MB FP32, 163.4 KFLOPs per frame) to strip away every $O(V^2)$ graph attention matrix and sequential GRU state. After rest-pose imputation, each frame is flattened into an 84-dimensional vector. That vector passes through a depthwise `TemporalMixingBlock1D` ($k=3$ with a residual SiLU skip) and a single two-layer LayerNorm-SiLU `ResidualMLPBlock`, then feeds its 6D rotations straight into the shared `BiomechanicalRoMClamper` and `DifferentiableFK` head.

Offline distillation (`distillation/distill_student.py`) begins by freezing the Teacher and precomputing its soft rotational and positional targets $(\mathbf{R}_T, \mathbf{P}_T)$ across the training windows. The Student then minimizes a five-term loss (`DistillationLoss` in `training/losses.py`):

$$\mathcal{L}_{\text{KD}} = 35.0\,\mathcal{L}_{\text{6D}}(\mathbf{R}_S, \mathbf{R}_T) + 0.45\,\mathcal{L}_{w}(\mathbf{P}_S, \mathbf{P}_T) + 0.55\,\mathcal{L}_{w}(\mathbf{P}_S, \mathbf{P}_{\text{GT}}) + 25.0\,\mathcal{L}_{\text{6D}}(\mathbf{R}_S, \mathbf{R}_{\text{GT}}) + 0.35\,\mathcal{L}_{\text{smooth}}(\mathbf{P}_S, \mathbf{P}_{\text{GT}}) \tag{12}$$

In Equation 12, $\mathcal{L}_{\text{6D}}$ adds 6D vector MSE ($1.0\times$) to $0.5\times$ an equal ($0.5/0.5$) blend of the Riemannian geodesic angle on $\text{SO}(3)$ ($\arccos((\text{tr}(\mathbf{R}_1^\top \mathbf{R}_2) - 1)/2)$) and the chordal rotation loss $(1 - \cos\theta)$. For the positional error $\mathcal{L}_w$, occluded joints ($m=0$) carry weight $1.5$ and visible joints ($m=1$) carry weight $1.0$. The smoothness term $\mathcal{L}_{\text{smooth}}$ matches both first-order velocity and second-order acceleration against ground truth. For a fair head-to-head baseline, we trained `UnconstrainedStudentMLP` (78,527 parameters) with the exact same MLP width and depth, except it regresses 63 raw XYZ coordinates under standard MSE with no 6D rotations, no RoM clamping, and no Forward Kinematics.

### 2.6 Formal Algorithms (Pseudocode)

```text
Algorithm 1: Mask-Aware Teacher Training & Hard Kinematic Projection (training/train_teacher.py)
Input : Hybrid dataset D_train (2,880 multi-rate T=8 windows), canonical bone lengths L, RoM bounds [theta_min, theta_max]
Output: Trained Teacher weights Theta_T (SpatioTemporalGAE)
1.  Initialize SpatioTemporalGAE weights Theta_T, AdamW(lr=4e-3, wd=1e-4), CosineAnnealingLR(T_max=30, eta_min=1.5e-4)
2.  For epoch = 1 to 30 do:
3.      Shuffle D_train into mini-batches of size B = 96
4.      For each mini-batch (X_obs, M, P_gt, R6d_gt) in D_train do:
5.          Impute occluded joints: X_imp = M * X_obs + (1 - M) * X_rest
6.          Run fast temporal-kinematic residual pathway -> (P_fast, R6d_fast)
7.          Compute L_fast = MPJPELoss(P_fast, P_gt, w_occ=1.5) + 45.0*Rot6DLoss(R6d_fast, R6d_gt) + 0.45*TempLoss(P_fast, P_gt)
8.          Backpropagate L_fast, clip gradient norm <= 2.0, update Theta_T
9.      End For
10.     For two mini-batches (192 windows) do end-to-end 3-Layer GAT + Bi-GRU step:
11.         Build 7D node features f_in = [X_imp || M || M*(X_obs - X_rest)] and project with e_joint + h_pose
12.         For l = 1 to 3: compute visibility-gated GAT logits e_ij^(h) = Score(q_i, k_j) + B_hij - gamma_h*(1 - m_j)
13.         Fuse temporal context via DepthwiseConv1D(k=3) + Bi-GRU -> predict raw 6D rotations d_raw
14.         Map R_raw = GramSchmidt(d_raw) -> extract theta via C1 Taylor surrogate -> clamp theta_c = mu + Delta*tanh(...)
15.         Traverse DifferentiableFK: R_glob[j] = R_glob[p(j)] @ R_loc[j]; P_pred[j] = P_pred[p(j)] + R_glob[j] @ v_rest[j]
16.         Compute total loss L_T = L_pos + 45.0*L_rot + 0.45*L_temp; backpropagate, clip <= 2.0, update Theta_T
17.     End For
18.     Evaluate on 50%-occlusion held-out validation tier; retain checkpoint with lowest Overall MPJPE
19. End For
20. Return best checkpoint checkpoints/teacher_st_gae.pt
```

```text
Algorithm 2: Co-Manifold Knowledge Distillation & Real-Time Edge Inference (distillation/, deployment/)
Input : Frozen Teacher Theta_T, D_train (2,880 windows), live telemetry stream (Webcam / iPhone Continuity Camera / UDP)
Output: Exported ONNX graph student_kinematic_fk.onnx (433.2 KB) and repaired 3D skeleton P_hat in R^(21 x 3)
--- Phase A: Offline Knowledge Distillation (35 Epochs) ---
1.  Freeze Theta_T; precompute Teacher soft targets (P_T, R6d_T) for all windows in D_train
2.  Initialize StudentKinematicMLP weights Theta_S, AdamW(lr=4.5e-3, wd=1e-4), CosineAnnealingLR(T_max=35, eta_min=1e-4)
3.  For epoch = 1 to 35 do:
4.      For each mini-batch (B = 96) do:
5.          Impute X_imp, flatten to 84D, run TemporalMixingBlock1D + 1 two-layer ResidualMLPBlock -> d_S
6.          Pass d_S through shared BiomechanicalRoMClamper + DifferentiableFK -> (P_S, R6d_S)
7.          Compute 5-term L_KD (Eq. 12); backpropagate, clip gradient norm <= 2.0, update Theta_S
8.      End For
9.  End For
10. Export Theta_S to static ONNX Opset 17 (student_kinematic_fk.onnx); verify max PyTorch-ONNX diff < 2.5e-4 mm
--- Phase B: Real-Time Edge Deployment Loop ---
11. Load ONNX Runtime session (CoreMLExecutionProvider on macOS or CPUExecutionProvider on x86_64)
12. For each incoming frame t from MediaPipeCameraStreamer or ARKitUDPStreamer do:
13.     Center keypoints at wrist joint 0, divide by S_palm = 100.0 mm, apply occlusion visibility mask m_t
14.     Append [x_tilde_t, m_t] to sliding window buffer X_win of shape (1, T, 21, 4)
15.     Execute ONNX session: (P_hat_mm, R6d_hat) <- ORT.run(X_win)  [1.242 ms CoreML / 1.792 ms x86 CPU]
16.     Render 3-panel OpenCV HUD (Raw Input | Unconstrained XYZ MLP | Constrained 6D-FK Student)
17. End For
```

---

## 3. Experimental Results and Analysis

### 3.1 Dataset Details, Splits, and Experimental Configurations

Fixed random seeds and a saved index split (`data/splits/split_indices.json`) keep the evaluation completely clean. No test clip leaks into training or distillation. Our main hybrid corpus holds 1,200 base sequences ($T=8$ frames each, split evenly between FreiHAND-anchored real motion clips and procedural clinical gestures), partitioned 80/20 into 960 training sequences and 240 held-out test sequences. Sweeping across 30%, 50%, and 70% occlusion expands that pool to **2,880 training windows (23,040 frames)** and **720 held-out test windows (5,760 frames)**.

We tested out-of-split generalization separately. An independent 120-sequence synthetic gloved stress-test benchmark (`data/custom_gloved_dataset.npz`, 960 frames per tier across 30%, 50%, and 70% occlusion) was generated on a separate random seed via `data/record_custom_gloved.py --mode generate_benchmark` with $\alpha_{\text{stiff}}=0.12$, $\rho=0.65$, $\sigma=4.5\text{ mm}$, $12.0\text{ mm}$ fingertip spikes, and $R_{\text{cyl}}=28.0\text{ mm}$. We never overwrote this `.npz` file with webcam frames; live laptop webcam and iPhone Continuity Camera runs happened in separate interactive sessions. For the cross-subject bone-length audit in Section 3.6, we loaded all **32,560 raw, un-harmonized 3D human hand captures** straight from `data/raw/freihand_xyz.json` across 32 subjects without bone-length rescaling.

Table 3 lists our exact training hyperparameters and measured test hardware setups.

| Component / Model | Params (FP32 Size) | Training Setup (Epochs / Batch / Optimizer / LR) | Objective Function & Key Weights |
| :--- | :---: | :--- | :--- |
| `SpatioTemporalGAE` (Teacher) | 520,189 (1.99 MB) | 30 epochs, B=96, AdamW ($4.0\times 10^{-3}$, wd $10^{-4}$), Cosine ($\eta_{\min}=1.5\times 10^{-4}$) | $1.0\,\mathcal{L}_w + 45.0\,\mathcal{L}_{\text{6D}} + 0.45\,\mathcal{L}_{\text{temp}}$ ($w_{\text{occ}}=1.5$, clip $2.0$) |
| `SpatialOnlyGAE` (Ablation) | 461,693 (1.77 MB) | 25 epochs, B=128, AdamW ($3.5\times 10^{-3}$, wd $10^{-4}$), Cosine ($\eta_{\min}=2.0\times 10^{-4}$) | $1.0\,\mathcal{L}_w + 30.0\,\mathcal{L}_{\text{6D}}$ ($w_{\text{occ}}=1.3$, no temporal loss) |
| `StudentKinematicMLP` (Student) | 78,398 (0.30 MB) | 35 epochs, B=96, AdamW ($4.5\times 10^{-3}$, wd $10^{-4}$), Cosine ($\eta_{\min}=1.0\times 10^{-4}$) | 5-term `DistillationLoss` (Eq. 12: 35.0, 0.45, 0.55, 25.0, 0.35) |
| `UnconstrainedStudentMLP` (Ablation) | 78,527 (0.30 MB) | 25 epochs, B=128, AdamW ($2.0\times 10^{-3}$, wd $10^{-4}$), Cosine ($\eta_{\min}=2.0\times 10^{-4}$) | Direct 3D XYZ `F.mse_loss` on 63 coordinates (no FK / RoM) |
| **Measured Host 1 (MacBook Air)** | — | Apple Silicon M-Series (10 logical ARM64 cores, macOS) | PyTorch 2.8.0 (`MPS`), ONNX Runtime 1.19.2 (`CoreML`) |
| **Measured Host 2 (Windows PC)** | — | Intel 24-logical-core x86_64 CPU, Windows 11 | PyTorch 2.15.0 (`CPU`), ONNX Runtime 1.31.1 (`CPU`) |

*Table 3: Exact model training configurations (`training/train_teacher.py`, `distillation/distill_student.py`) and measured physical hardware environments (`results/benchmark_macbook_air.json`, `results/benchmark_windows_pc.json`).*

### 3.2 Evaluation Metrics

Every run of `training/evaluate_and_plot.py` logs six core metrics. For raw positional accuracy, we compute Overall, Visible ($m=1$), and Occluded ($m=0$) Mean Per-Joint Position Error (MPJPE, in mm), plus Procrustes-Aligned MPJPE (PA-MPJPE) after per-frame rigid $\text{SIM}(3)$ alignment to separate local finger pose error from global wrist drift. Skeletal rigidity is checked through within-subject temporal bone-length drift $\varepsilon_{\text{drift}} = \frac{1}{20}\sum_{j=1}^{20} |\|\hat{\mathbf{P}}_j - \hat{\mathbf{P}}_{p(j)}\|_2 - L_j|$; Section 3.6 pairs this with cross-subject anthropometric bone error ($\varepsilon_{\text{anthro}}$) on raw FreiHAND scans. For anatomical plausibility, per-joint biomechanical validity counts the fraction of frames that hold max single-bone drift $\le 5.0\text{ mm}$, all 15 inter-segment angles inside $[0^\circ, 125^\circ]$, and dorsal hinge hyperextension $\le 15^\circ$. We also check whole-hand 3D inter-finger clearance ($\ge 10.0\text{ mm}$). Temporal smoothness comes from mean second-order finite-difference acceleration $\|\mathbf{P}_{t+1} - 2\mathbf{P}_t + \mathbf{P}_{t-1}\|_2$ ($\text{mm/frame}^2$). To gauge practical downstream utility, we also track how many repaired clips match their ground-truth gesture prototype within $<15\text{ mm}$ MPJPE and $<3.5\text{ mm}$ bone error.

### 3.3 Held-Out Multi-Rate Occlusion Ablation Study

Table 4 reports held-out test metrics across 30%, 50%, and 70% tool occlusion (`results/metrics_summary.json`). Figures 2 and 3 visualize how pose error and anatomical validity shift across all five pipelines.

| Occlusion Tier | Evaluated Model / Pipeline | Overall MPJPE (mm) $\downarrow$ | Visible MPJPE (mm) $\downarrow$ | Occluded MPJPE (mm) $\downarrow$ | PA-MPJPE (mm) $\downarrow$ | Bone Drift $\varepsilon_{\text{drift}}$ (mm) $\downarrow$ | Per-Joint Bio-Valid (%) $\uparrow$ | Temporal Jitter $\downarrow$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **30% Occ.** | Corrupted Input (Raw Gloved/Occluded) | 35.55 | 8.61 | 102.89 | 36.37 | 15.2458 | 0.00% | 28.88 |
| *(6/21 joints)* | `UnconstrainedStudentMLP` (Direct XYZ) | 8.23 | 6.31 | 13.04 | 7.01 | 1.9598 | 44.43% | 10.27 |
| | `SpatialOnlyGAE` (GAT + 6D FK, no GRU) | 6.77 | 4.98 | 11.25 | 5.65 | $3.4\times 10^{-6}$ | 100.00% | 11.49 |
| | **`Teacher ST-GAE` (GAT + Bi-GRU + FK)** | **5.56** | **4.35** | **8.56** | **4.40** | **$3.4\times 10^{-6}$** | **100.00%** | **7.52** |
| | **`StudentKinematicMLP` (Distilled FK)** | **5.93** | **4.49** | **9.53** | **4.81** | **$3.4\times 10^{-6}$** | **100.00%** | **7.77** |
| **50% Occ.** | Corrupted Input (Raw Gloved/Occluded) | 52.08 | 8.25 | 100.29 | 38.59 | 19.9593 | 0.00% | 25.67 |
| *(10/21 joints)* | `UnconstrainedStudentMLP` (Direct XYZ) | 9.95 | 6.02 | 14.27 | 8.18 | 2.3052 | 29.95% | 11.51 |
| | `SpatialOnlyGAE` (GAT + 6D FK, no GRU) | 8.41 | 4.73 | 12.45 | 6.84 | $3.4\times 10^{-6}$ | 100.00% | 13.26 |
| | **`Teacher ST-GAE` (GAT + Bi-GRU + FK)** | **6.51** | **4.15** | **9.09** | **5.00** | **$3.4\times 10^{-6}$** | **100.00%** | **7.81** |
| | **`StudentKinematicMLP` (Distilled FK)** | **7.04** | **4.32** | **10.02** | **5.50** | **$3.4\times 10^{-6}$** | **100.00%** | **8.27** |
| **70% Occ.** | Corrupted Input (Raw Gloved/Occluded) | 70.38 | 7.79 | 95.41 | 38.71 | 26.9799 | 0.00% | 14.52 |
| *(15/21 joints)* | `UnconstrainedStudentMLP` (Direct XYZ) | 13.69 | 5.50 | 16.96 | 10.38 | 2.8240 | 24.95% | 12.08 |
| | `SpatialOnlyGAE` (GAT + 6D FK, no GRU) | 12.58 | 4.40 | 15.85 | 9.42 | $3.4\times 10^{-6}$ | 100.00% | 14.71 |
| | **`Teacher ST-GAE` (GAT + Bi-GRU + FK)** | **10.32** | **4.06** | **12.83** | **7.52** | **$3.3\times 10^{-6}$** | **100.00%** | **7.39** |
| | **`StudentKinematicMLP` (Distilled FK)** | **11.15** | **4.05** | **13.98** | **8.33** | **$3.4\times 10^{-6}$** | **100.00%** | **9.00** |

*Table 4: Held-out test split ablation across 30%, 50%, and 70% surgical tool occlusion ($N_{\text{test}}=240$ sequences per tier, 5,760 frames total). Temporal bone drift $\varepsilon_{\text{drift}}$ for our 6D-FK models gives the measured PyTorch FP32 mean residual (max $1.91\times 10^{-5}\text{ mm}$ on canonical `seed=42`, $\le 2.29\times 10^{-5}\text{ mm}$ across all multi-rate seeds), which rounds to $0.0000\text{ mm}$ at four decimal places.*

![Figure 2: Occlusion Resilience Curves Across 30%, 50%, and 70% Contiguous Tool Masking](../results/figures/fig1_occlusion_robustness.png)

![Figure 3: Bone-Length Error and Per-Joint Biomechanical Validity Across Occlusion Tiers](../results/figures/fig2_bone_length_and_biovalidity.png)

Two ablation comparisons in Table 4 stand out immediately. Both `StudentKinematicMLP` (78,398 params) and `UnconstrainedStudentMLP` (78,527 params) share the exact same MLP width and depth, so they isolate the kinematic head cleanly. Strip off the 6D-FK head at 50% occlusion, and overall MPJPE jumps from 7.04 mm to 9.95 mm ($+41.3\%$ error) as strict biomechanical validity collapses from 100.0% down to **29.95%** (and **24.95%** at 70% occlusion). Once half the hand vanishes, a free-coordinate MLP drags hidden fingertips back toward the palm mean, shrinking individual phalanges by over 5 mm. Validation logs (`results/student_distillation_history.json`) rule out under-training as the cause: `UnconstrainedStudentMLP` dropped from 22.30 mm (epoch 1) to 10.15 mm (epoch 20) and plateaued at 9.95 mm by epoch 25 (a 0.20 mm shift over the last five epochs).

Dropping temporal recurrence hurts almost as badly. When we strip the Bidirectional GRU and 1D temporal convolution out of `Teacher ST-GAE` to form `SpatialOnlyGAE`, 50%-occlusion MPJPE climbs from 6.51 mm to 8.41 mm (+29.2% relative to Teacher), and acceleration jitter jumps from 7.81 to 13.26 $\text{mm/frame}^2$. Under 70% occlusion, that temporal path cuts jitter nearly in half (14.71 down to 7.39 $\text{mm/frame}^2$) because the GRU carries posture momentum across heavily masked frames. One data artifact in the raw input rows also deserves a quick explanation: `Corrupted Input` occluded MPJPE declines from 102.89 to 95.41 mm and raw jitter drops from 28.88 to 14.52 $\text{mm/frame}^2$ between 30% and 70% occlusion. At 30%, only distal fingertips (the joints farthest from the wrist origin) are zeroed out; at 70%, proximal MCP and PIP joints closer to $(0,0,0)$ enter the masked set too, lowering mean distance to zero and flattening frame-to-frame motion across 15 zeroed landmarks.

Distillation produced a result we did not initially expect. `StudentKinematicMLP` carries $5.89\times$ fewer parameters than `SpatialOnlyGAE` and runs zero graph attention at inference. Yet it beats `SpatialOnlyGAE` across all three occlusion levels: 5.93 vs. 6.77 mm at 30%, 7.04 vs. 8.41 mm at 50%, and 11.15 vs. 12.58 mm at 70%. It also cuts 50%-occlusion temporal jitter by 37.6%. To test whether these gains hold statistically across clips and are not driven by a few outliers, we ran two-sided paired Wilcoxon signed-rank tests over all $N=240$ held-out test sequences (`seed=42`). At 50% occlusion, per-sequence MPJPE is $7.00 \pm 2.89\text{ mm}$ (IQR $3.47\text{ mm}$) for `StudentKinematicMLP` versus $9.98 \pm 3.04\text{ mm}$ (IQR $3.54\text{ mm}$) for `UnconstrainedStudentMLP` ($p = 1.59 \times 10^{-40}$) and $8.41 \pm 3.24\text{ mm}$ (IQR $3.90\text{ mm}$) for `SpatialOnlyGAE` ($p = 2.85 \times 10^{-32}$). Every paired contrast (`Student` vs. `Unconstrained`, `Teacher` vs. `SpatialOnly`, and `Student` vs. `SpatialOnly`) remains highly significant ($p < 10^{-21}$) across all three occlusion tiers.

### 3.4 Independent Synthetic Gloved Stress-Test Benchmark & 3D Qualitative Repair

Table 5 tests generalization on `data/custom_gloved_dataset.npz`, an independent set of 120 unseen sequences built on a separate random seed with 12% glove stiffness, AR(1) specular noise, and tool clipping. Figures 4 and 5 show per-frame fingertip smoothness and qualitative 3D hand repairs.

| Synthetic Gloved Tier | Method / Pipeline | Overall MPJPE (mm) $\downarrow$ | Visible MPJPE (mm) $\downarrow$ | Occluded MPJPE (mm) $\downarrow$ | PA-MPJPE (mm) $\downarrow$ | Bone Drift (mm) $\downarrow$ | Bio-Valid (%) $\uparrow$ | Temporal Jitter $\downarrow$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **30% Occ.** | Corrupted Input | 36.06 | 8.52 | 104.91 | 36.96 | 15.3481 | 0.00% | 29.28 |
| | `UnconstrainedStudentMLP` | 8.32 | 6.41 | 13.08 | 6.96 | 1.9766 | 42.29% | 10.17 |
| | `SpatialOnlyGAE` | 6.89 | 5.08 | 11.41 | 5.64 | $3.4\times 10^{-6}$ | 100.00% | 11.19 |
| | **`Teacher ST-GAE`** | **5.77** | **4.48** | **8.99** | **4.58** | **$3.4\times 10^{-6}$** | **100.00%** | **7.70** |
| | **`StudentKinematicMLP`** | **6.07** | **4.61** | **9.72** | **4.90** | **$3.4\times 10^{-6}$** | **100.00%** | **7.94** |
| **50% Occ.** | Corrupted Input | 52.33 | 8.31 | 100.76 | 39.01 | 20.4175 | 0.00% | 26.32 |
| | `UnconstrainedStudentMLP` | 9.71 | 6.10 | 13.68 | 7.88 | 2.2508 | 30.73% | 11.37 |
| | `SpatialOnlyGAE` | 8.35 | 4.71 | 12.34 | 6.72 | $3.4\times 10^{-6}$ | 100.00% | 12.90 |
| | **`Teacher ST-GAE`** | **6.37** | **4.07** | **8.89** | **4.88** | **$3.4\times 10^{-6}$** | **100.00%** | **7.91** |
| | **`StudentKinematicMLP`** | **7.01** | **4.25** | **10.04** | **5.42** | **$3.4\times 10^{-6}$** | **100.00%** | **8.36** |
| **70% Occ.** | Corrupted Input | 70.83 | 7.72 | 96.08 | 39.18 | 27.4015 | 0.00% | 16.35 |
| | `UnconstrainedStudentMLP` | 13.48 | 5.64 | 16.61 | 10.07 | 2.7963 | 23.75% | 12.26 |
| | `SpatialOnlyGAE` | 11.95 | 4.55 | 14.91 | 8.75 | $3.4\times 10^{-6}$ | 100.00% | 15.07 |
| | **`Teacher ST-GAE`** | **9.43** | **4.14** | **11.54** | **6.58** | **$3.3\times 10^{-6}$** | **100.00%** | **8.18** |
| | **`StudentKinematicMLP`** | **10.19** | **4.14** | **12.61** | **7.24** | **$3.4\times 10^{-6}$** | **100.00%** | **9.04** |

*Table 5: Evaluation on the independent 120-sequence synthetic gloved stress-test benchmark (`data/custom_gloved_dataset.npz`, exact values from `results/metrics_summary.json`).*

![Figure 4: Temporal Jitter Suppression and Distillation Convergence Across Epochs](../results/figures/fig3_temporal_jitter_comparison.png)

![Figure 5: Qualitative 3D Hand Skeleton Reconstruction Under Severe 70% Surgical Tool Occlusion (15/21 Joints Masked)](../results/figures/fig4_qualitative_3d_hand_repair.png)

Scores on `custom_gloved_dataset.npz` stay within 0.1 to 0.9 mm of the primary held-out split across every tier. Neither model overfit the original split. Look at Figure 5 and the difference is obvious: corrupted inputs collapse whole fingers into the wrist origin, and the unconstrained XYZ MLP stretches phalanges unevenly. `StudentKinematicMLP` restores natural finger curvature and keeps every segment length steady.

### 3.5 Phalanx Depth Decomposition, Per-Gesture Error, and Downstream Utility

One overall MPJPE number hides how error builds up along each finger ray. Figure 6 splits 50%-occlusion errors by anatomical depth, gesture class, and downstream retrieval accuracy.

![Figure 6: Granular Phalanx Hierarchy Error, Per-Gesture Robustness, and Downstream Utility](../results/figures/fig7_fds_granular_and_gesture_utility.png)

Cylindrical tool clipping removes fingertips first, and angular errors multiply outward along each kinematic chain. To see that cascade clearly, Figure 6 groups landmarks by tree depth from the wrist: Depth 1 covers the Thumb CMC and four finger MCPs ($J_{1,5,9,13,17}$), Depth 2 covers the Thumb MCP and PIPs ($J_{2,6,10,14,18}$), Depth 3 covers the Thumb IP and DIPs ($J_{3,7,11,15,19}$), and Depth 4 covers all five fingertips ($J_{4,8,12,16,20}$). Corrupted input error climbs sharply outward: 18.34 mm at Depth 1, 50.36 mm at Depth 2, 68.98 mm at Depth 3, and 81.05 mm at Depth 4. `UnconstrainedStudentMLP` ends up at 16.90 mm on the fingertips (12.52 mm at Depth 3). `Teacher ST-GAE` holds fingertip error down to **10.98 mm**, and `StudentKinematicMLP` reaches **12.02 mm**. For the Student, that is a 28.9% distal error drop over unconstrained coordinate regression.

Breaking out the six gesture classes at 50% occlusion shows a clear pattern. Both constrained models get their tightest tracking on rigid-grip and planar motions: *Needle Driver* (4.25 mm Teacher / 5.44 mm Student) and *Flat Palpation* (4.33 mm / 5.21 mm). The biggest gap over unconstrained XYZ regression appears on highly articulated *Flexion Waves*. There, MPJPE falls from 12.64 mm (`UnconstrainedStudentMLP`) down to 7.15 mm (Teacher) and 7.74 mm (Student). Downstream gesture retrieval tracks the same curve. Raw occluded streams score 0.0% valid retrieval across all tiers. `StudentKinematicMLP` recovers **89.17%, 76.25%, and 39.17%** valid retrieval at 30%, 50%, and 70% occlusion (`Teacher ST-GAE` hits **87.08%, 77.92%, 46.67%**). Both stay ahead of `UnconstrainedStudentMLP` (82.50%, 69.17%, 26.67%) in every tier. At 30% occlusion, `StudentKinematicMLP` edges past `Teacher ST-GAE` by 2.09 points despite a 0.37 mm higher mean MPJPE because distillation slightly trims tail dispersion near the 15 mm retrieval cutoff (Student per-sequence IQR is $2.82\text{ mm}$ and SD $2.23\text{ mm}$, compared to Teacher IQR $3.22\text{ mm}$ and SD $2.32\text{ mm}$).

### 3.6 Cross-Subject Anthropometric Variance vs. Isometric Temporal Drift (Raw FreiHAND)

Claiming a flat `0.0000 mm` error or `100.0%` validity deserves healthy skepticism. Those numbers mix a mathematical property of the Forward Kinematics layer with empirical test accuracy. In Tables 4 and 5, ground-truth test poses were mapped onto canonical bone lengths $L_j$ beforehand. That means the tiny bone drift we observe ($3.4 \times 10^{-6}\text{ mm}$ mean and $1.91 \times 10^{-5}\text{ mm}$ max on `seed=42` in PyTorch FP32, plus $1.1 \times 10^{-5}\text{ mm}$ in ONNX Runtime with $\le 2.46 \times 10^{-4}\text{ mm}$ ONNX-PyTorch coordinate parity) strictly tracks **within-subject temporal stability under occlusion**.

Real people vary widely in hand size and finger-to-palm ratios. To measure honest, non-zero cross-subject anthropometric bone error ($\varepsilon_{\text{anthro}}$), we ran fixed-ratio FK templates straight against all **32,560 raw, un-harmonized human hand captures** spanning 32 subjects in `FreiHAND_pub_v2` (`data/raw/freihand_xyz.json`). Across those 32,560 scans, Wrist-to-Middle-MCP alone spans $92.40 \pm 7.16\text{ mm}$, and Index MCP-to-PIP spans $29.99 \pm 3.70\text{ mm}$. Table 6 breaks down cross-subject error under three calibration strategies.

| Calibration Mode (Raw Un-Harmonized `FreiHAND_pub_v2`, $N = 32,560$) | Mean Bone Error $\varepsilon_{\text{anthro}}$ (mm) $\downarrow$ | Relative Bone Error (%) $\downarrow$ | Primary Residual Source |
| :--- | :---: | :---: | :--- |
| 1. Uncalibrated Population-Mean FK Template | $3.00 \pm 2.61\text{ mm}$ | 9.06% | Global hand-size differences across subjects |
| 2. Single-Scalar Palm-Scale Calibrated FK (`calibrate_bone_lengths`) | **$1.56 \pm 1.48\text{ mm}$** | **5.77%** | Per-finger proportion mismatch ($-48.0\%$ vs. uncalibrated) |
| 3. Oracle Isotropic Global Scale (1-DoF Scaling Lower Bound) | $1.40 \pm 1.24\text{ mm}$ | 5.17% | Irreducible human allometric phalanx-ratio variance |

*Table 6: Cross-subject anthropometric bone-length error evaluated across all 32,560 raw, un-harmonized human hand poses in `FreiHAND_pub_v2`.*

A single scalar palm measurement removes nearly half the cross-subject error. Rescaling the template from one observed palm segment cuts real cross-subject error by 48.0% and lowers mean bone residual from $3.00\text{ mm}$ (9.06%) down to $1.56\text{ mm}$ (5.77%), right beside the $1.40\text{ mm}$ (5.17%) theoretical floor of single-scalar isotropic scaling. Closing that final 1.40 mm residual requires calibrating all 20 bone segments separately during a brief multi-frame setup.

Biomechanical validity needs the same caveat. `BiomechanicalRoMClamper` forces 100.0% of individual Euler angles inside clinical limits, yet clamping each joint on its own cannot stop neighboring fingers from drifting too close in 3D space. We checked whole-hand **3D inter-finger soft-tissue clearance** ($\ge 10.0\text{ mm}$ separation across all non-parent joint pairs on the Index, Middle, Ring, and Pinky PIP, DIP, and fingertip landmarks) over the held-out test set. `Teacher ST-GAE` clears **95.00%, 96.04%, and 98.44%** of frames at 30%, 50%, and 70% occlusion, and `StudentKinematicMLP` clears **96.98%, 97.34%, and 98.54%**. Clean ground-truth poses themselves score **94.17%** because adjacent fingers physically press together during tight surgical pinches.

### 3.7 Cross-Hardware Edge Profiling and Live Telemetry Demonstration

We exported `StudentKinematicMLP` to a 433.2 KB ONNX Opset 17 file (`checkpoints/student_kinematic_fk.onnx`) and timed it on two physically measured machines (`results/benchmark_macbook_air.json` and `results/benchmark_windows_pc.json`). Table 7 collects those unamortized single-frame ($T=1$) and full-window ($T=8$) edge measurements alongside unmeasured embedded targets. For visual comparison with published desktop networks, Figure 7 plots amortized per-frame latency ($T=8$ window divided by 8 from `results/metrics_summary.json`, e.g., $0.11\text{ ms/frame}$ for the ONNX Student) against accuracy and serialized footprint, so readers should treat Figure 7 as amortized throughput and Table 7 as exact wall-clock streaming latency. Figure 8 captures a replay-mode snapshot from our 3-panel telemetry dashboard.

| Hardware Platform | Execution Backend | Status | Teacher ST-GAE ($T=8$) | Student ONNX ($T=1$) | Student ONNX ($T=8$ Window) | Bare-Metal NumPy `EdgeFK` ($T=1$) | ONNX-PyTorch Max Diff |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Apple MacBook Air (M-Series ARM64)** | ORT `CoreML` / PyTorch `MPS` | **Measured** | 6.032 ms (165.8 FPS) | **1.242 ms (804.9 FPS)** | **1.935 ms (516.7 win/s)** | **0.0725 ms (13.79 kHz)** | 0.000246 mm |
| **Windows 11 PC (Intel 24-Thread CPU)** | ORT `CPUExecutionProvider` | **Measured** | 29.340 ms (34.1 FPS) | **1.792 ms (557.9 FPS)** | **2.546 ms (392.8 win/s)** | **0.1994 ms (5.02 kHz)** | 0.000141 mm |
| **NVIDIA Jetson Nano 4GB** | TensorRT FP16 / CUDA | *Not Yet Benchmarked* | — | — | — | — | Future Target |
| **Raspberry Pi 5 (ARM64)** | ORT ARM64 NEON CPU | *Not Yet Benchmarked* | — | — | — | — | Future Target |

*Table 7: Measured cross-hardware inference latency and throughput (`results/benchmark_macbook_air.json`, `results/benchmark_windows_pc.json`). Single-frame ($T=1$) Student ONNX runs at 804.9 FPS on Apple Silicon (P95 1.288 ms) and 557.9 FPS on x86_64 CPU (P95 2.220 ms), giving an $11.53\times$ window speedup ($16.37\times$ streaming speedup) over the CPU Teacher.*

![Figure 7: Pareto Frontier of Accuracy (MPJPE), Amortized Per-Frame Window Latency (`metrics_summary.json`, $T=8$ divided by 8), and Serialized Model Footprint (Table 7 lists exact unamortized $T=1$ and $T=8$ physical timings)](../results/figures/fig5_edge_latency_pareto.png)

![Figure 8: 3-Panel Telemetry Repair Dashboard Snapshot (`deployment/live_demo.py`, replay mode on `custom_gloved_dataset.npz`, ONNX Runtime CPUExecutionProvider)](../results/figures/fig6_live_demo_dashboard.png)

We ran `deployment/live_demo.py` live on a laptop webcam and on an **iPhone connected over Apple Continuity Camera** into MediaPipe Hands (`MediaPipeCameraStreamer`), across both **bare hands** and **real protective gloves**. Overlaying simulated 30%–70% tool occlusion onto live keypoints made the failure mode obvious immediately. The middle panel (`UnconstrainedStudentMLP`) showed shrunken fingers and backward-buckled joints; the right panel (`StudentKinematicMLP` + `EdgeFK`) held steady bone proportions in real time. We also verified the UDP JSON receiver (`ARKitUDPStreamer` on port 5005, `data/iphone_parser.py --mode test`) via local loopback packets, which logged `0.080 ms` of parse and retargeting overhead ($1.872\text{ ms}$ combined parse plus ONNX repair latency on Windows CPU). No standalone iPhone ARKit app was built this semester. Every physical iPhone session used Continuity Camera capture.

### 3.8 Key Observations and Limitations

Two core lessons stand out from our ablations and timing runs. Baking rigid bone lengths and smooth $\tanh$ joint-angle bounds directly into the network output layer beats soft training losses as soon as large sections of the hand vanish. At 50% occlusion, the 6D-FK head cuts MPJPE by 29.2% relative to an equal-width direct-XYZ MLP and keeps per-joint validity at 100.0% versus 29.95%. Co-manifold distillation pays off just as clearly. Stripping out graph attention and the Bi-GRU cuts compute by $137.3\times$ and shrinks the exported model to 433.2 KB, yet `StudentKinematicMLP` stays within 0.53 mm of the Teacher at 50% occlusion without losing temporal smoothness.

Several practical gaps still need work next semester. Neither the **NVIDIA Jetson Nano 4GB** nor the **Raspberry Pi 5** was physically benchmarked yet, so actual TensorRT FP16 and ARM Cortex-A76 latencies must be timed on-device before making embedded hardware claims. On the data side, `custom_gloved_dataset.npz` uses synthetic glove physics for its ground truth and not multi-camera studio capture with physical gloves; real gloved hands were evaluated qualitatively through live webcam and Continuity Camera sessions. Single-scalar palm scaling also leaves a $1.56\text{ mm}$ ($5.77\%$) cross-subject bone residual on raw FreiHAND scans. Fixing that will take per-bone multi-frame calibration and a differentiable 3D inter-finger collision penalty.

Taken together, the five project objectives laid out in Section 1.4 are met on our measured desktop and Apple Silicon setups. The zero-leakage FreiHAND-plus-MANO benchmark, hard 6D-to-$\tanh$-to-FK kinematic manifold, mask-aware Teacher, distilled 78.4K Student, and live MediaPipe/Continuity Camera demo work together end-to-end with verified statistical significance ($p < 10^{-21}$ across all occlusion tiers). Completing on-device Jetson Nano profiling and multi-view gloved ground-truth capture will directly position this system for peer-reviewed publication and hardware patent filing.

---

## 4. References

[1] C. Zimmermann, D. Ceylan, J. Yang, B. Russell, M. Argus, and T. Brox, "FreiHAND: A Dataset for Markerless Capture of Hand Pose and Shape from Single RGB Images," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2019, pp. 813–822, arXiv:1909.04349.

[2] S. Hampali, M. Rad, M. Oberweger, and V. Lepetit, "HOnnotate: A Method for 3D Annotation of Hand and Object Poses," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2020, pp. 3196–3206, arXiv:1907.01481.

[3] Y.-W. Chao et al., "DexYCB: A Benchmark for Capturing Hand Grasping of Objects," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2021, pp. 9044–9053, arXiv:2104.04631.

[4] G. Moon, S.-I. Yu, H. Wen, T. Shiratori, and K. M. Lee, "InterHand2.6M: A Dataset and Baseline for 3D Interacting Hand Pose Estimation from a Single RGB Image," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, vol. 12365, 2020, pp. 548–564, arXiv:2008.09309.

[5] L. Ge, Z. Ren, Y. Li, Z. Xue, Y. Wang, J. Cai, and J. Yuan, "3D Hand Shape and Pose Estimation from a Single RGB Image," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2019, pp. 10833–10842, arXiv:1903.00812.

[6] B. Doosti, S. Naha, M. Mirbagheri, and D. Crandall, "HOPE-Net: A Graph-based Model for Hand-Object Pose Estimation," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2020, pp. 6608–6617, arXiv:2004.00060.

[7] H. Choi, G. Moon, and K. M. Lee, "Pose2Mesh: Graph Convolutional Network for 3D Human Pose and Mesh Recovery from a 2D Human Pose," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, vol. 12352, 2020, pp. 769–787, arXiv:2008.09047.

[8] J. Park, Y. Oh, G. Moon, H. Choi, and K. M. Lee, "HandOccNet: Occlusion-Robust 3D Hand Mesh Estimation Network," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2022, pp. 1496–1505, arXiv:2203.14564.

[9] K. Lin, L. Wang, and Z. Liu, "End-to-End Human Pose and Mesh Reconstruction with Transformers," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2021, pp. 1954–1963, arXiv:2012.09760.

[10] I. Sárándi, T. Linder, K. O. Arras, and B. Leibe, "MeTRAbs: Metric-Scale Truncation-Robust Heatmaps for Absolute 3D Human Pose Estimation," *IEEE Trans. Biometrics, Behav., Identity Sci. (TBIOM)*, vol. 3, no. 1, pp. 16–30, 2021, arXiv:2007.07227.

[11] A. Spurr, U. Iqbal, P. Molchanov, O. Hilliges, and J. Kautz, "Weakly Supervised 3D Hand Pose Estimation via Biomechanical Constraints," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, vol. 12362, 2020, pp. 211–228, arXiv:2003.09282.

[12] Y. Zhou, C. Barnes, J. Lu, J. Yang, and H. Li, "On the Continuity of Rotation Representations in Neural Networks," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2019, pp. 5745–5753, arXiv:1812.07035.

[13] J. Romero, D. Tzionas, and M. J. Black, "Embodied Hands: Modeling and Capturing Hands and Bodies Together," *ACM Trans. Graph. (SIGGRAPH Asia)*, vol. 36, no. 6, Art. 245, 2017, doi: 10.1145/3130800.3130883.

[14] F. Zhang, V. Bazarevsky, A. Vakunov, A. Tkachenka, G. Sung, C.-L. Chang, and M. Grundmann, "MediaPipe Hands: On-device Real-time Hand Tracking," in *CVPR Workshop Comput. Vis. Augmented Virtual Reality*, 2020, arXiv:2006.10214.

[15] X. Chen, Y. Liu, Y. Dong, X. Zhang, C. Ma, Y. Xiong, Y. Zhang, and X. Guo, "MobRecon: Mobile-Friendly Hand Mesh Reconstruction from Monocular Image," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2022, pp. 20544–20554, arXiv:2112.02753.

[16] Q. Fu, X. Liu, R. Xu, J. C. Niebles, and K. M. Kitani, "Deformer: Dynamic Fusion Transformer for Robust Hand Pose Estimation," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2023, pp. 23600–23611, arXiv:2303.04991.

[17] R. Wang, S. Quek, G. Zheng, and M. Pollefeys, "POV-Surgery: A Dataset for Egocentric Hand and Tool Pose Estimation During Surgical Activities," in *Proc. Int. Conf. Med. Image Comput. Comput.-Assist. Interv. (MICCAI)*, 2023, pp. 440–450, arXiv:2307.10387.

[18] G. Pavlakos, D. Shan, I. Radosavovic, A. Kanazawa, D. Fouhey, and J. Malik, "Reconstructing Hands in 3D with Transformers (HaMeR)," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2024, pp. 9826–9836, arXiv:2312.05251.

[19] Y. Zhang, J. O. Kephart, and Q. Ji, "KNOWN-Hand: Weakly-Supervised 3D Hand Reconstruction with Knowledge Prior and Uncertainty Guidance," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2024, arXiv:2407.12307.

[20] H. Dong, A. Chharia, W. Gou, F. V. Carrasco, and F. De la Torre, "Hamba: Single-view 3D Hand Reconstruction with Graph-guided Bi-Scanning Mamba," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2024, arXiv:2407.09646.

[21] R. A. Potamias, J. Zhang, J. Deng, and S. Zafeiriou, "WiLoR: End-to-end 3D Hand Localization and Reconstruction in-the-wild," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2025, arXiv:2409.12259.

[22] H. A. Jillani, A. T. Aboukhadra, A. Elhayek, J. N. Malik, N. Robertini, and D. Stricker, "Fast-HaMeR: Boosting Hand Mesh Reconstruction using Knowledge Distillation," in *Proc. Int. Conf. Comput. Vis. Theory Appl. (VISAPP)*, 2026, arXiv:2603.16444.

[23] T. Fischer et al., "Markerless Multi-View 3D Surgical Gloved Hand and Instrument Tracking Under Operating Room Illumination," in *Int. J. Comput. Assist. Radiol. Surg. (CARS)*, 2026, arXiv:2601.15918.

[24] M. S. U. Khan, C. Y. Wang, T. Prokosch, M. Lorenz, B. Taetz, and D. Stricker, "IK-GAT: Amortized Inverse Kinematics via Graph Attention for Real-Time Human Avatar Animation," in *Proc. ACM SIGGRAPH / Eurographics Symp. Comput. Animat. (SCA)*, 2026, arXiv:2604.16629.

[25] W. B. Greene and J. D. Heckman, *The Clinical Measurement of Joint Motion*, Rosemont, IL, USA: American Academy of Orthopaedic Surgeons (AAOS), 1994.

[26] S. Brody, U. Alon, and E. Yahav, "How Attentive are Graph Attention Networks? (GATv2)," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2022, arXiv:2105.14491; building on P. Veličković et al., "Graph Attention Networks," in *Proc. ICLR*, 2018, arXiv:1710.10903.

[27] G. Hinton, O. Vinyals, and J. Dean, "Distilling the Knowledge in a Neural Network," in *NIPS Deep Learning and Representation Learning Workshop*, 2015, arXiv:1503.02531.
