# Qelvari: A Cross-Silo Privacy-Preserving Federated Intrusion Detection Mesh with Homomorphic Commitments, Subsampled Rényi Differential Privacy, and Head-Aware Byzantine Consensus

**Qelvari Open Research Initiative** — Repository: https://github.com/0xxay/Qelvari — Live Console: https://qelvari.vercel.app

---

## Abstract

Cross-silo network intrusion detection requires collaborative model training across sovereign institutions without exposing sensitive packet or flow telemetry or succumbing to Byzantine model poisoning. We present **Qelvari (v2.5)**, a privacy-preserving federated intrusion detection mesh connecting $K = 5$ institutional silos across heterogeneous network feature spaces. Qelvari introduces a zero-leakage preprocessing pipeline (`FederatedFeatureTransformer`) grounded in public RFC/IANA protocol vocabularies and additive per-silo sufficient statistics, paired with four Opacus-compatible PyTorch backbones (`MLPIDSModel`, `ResNetIDSModel`, `AttentionIDSModel`, and unsupervised `AutoencoderIDSModel`). Local training updates are protected via per-sample Opacus DP-SGD ($C = 1.0$) with subsampled Rényi Differential Privacy accounting ($\varepsilon_{\text{RDP}}$ at $\delta = 10^{-5}$), energy-conserving Top-$k$ sparsification ($\rho = 0.05$), drop-resilient pairwise `SecAgg+` masking, and 1536-bit RFC 3526 discrete-log homomorphic Pedersen commitments sealed into a SHA-256 hash-chained audit ledger. Across 3-round, 5-silo benchmarks on UNSW-NB15 (68 transformed features) and CICIDS2017 (78 features), Qelvari achieves 0.9191 accuracy (0.9412 ROC-AUC with `AttentionIDSModel`) and 0.9187 accuracy (0.9129 ROC-AUC with `ResNetIDSModel`), respectively, while `AutoencoderIDSModel` attains 0.9102 accuracy (0.9405 ROC-AUC) without attack labels. Under adversarial stress, `FedAvg` collapses to 0.6013 accuracy against $-25\times$ `model_scaling` and 0.4767 accuracy (0.8622 FPR) against stealth norm-bounded `adaptive_poisoning`, whereas Qelvari's head-aware defenses recover 0.9191 and 0.9193 accuracy, respectively. Under targeted `backdoor` trigger injection, `FLAME` halves Backdoor Attack Success Rate (`ASR`) from 0.2146 (`FedAvg`) to 0.1076. Increasing the DP noise multiplier from $\sigma = 0.50$ to $\sigma = 1.30$ lowers $\varepsilon_{\text{RDP}}$ from 19.6088 to 1.9566 while maintaining 0.9189 accuracy.

**Index Terms—** Federated Learning, Intrusion Detection Systems, Differential Privacy, Rényi Differential Privacy, Secure Aggregation, Pedersen Commitments, Byzantine Resilience, Cross-Silo Security.

---

## I. Introduction

Modern network intrusion detection systems (NIDS) face an acute data-sharing dilemma. Multi-stage intrusions, novel exploit payloads, and coordinated scanning campaigns span organizational boundaries, yet the telemetry required to train generalizable detectors—NetFlow records, protocol metadata, and flow statistics—cannot be pooled into a centralized data lake. Financial institutions (`Client 1 - Bank`), healthcare providers (`Client 2 - Hospital`), private enterprises (`Client 3 - Enterprise`), government agencies (`Client 4 - Government`), and cloud operators (`Client 5 - Cloud Provider`) are constrained by regulatory sovereignty, intellectual-property boundaries, and confidentiality obligations that prohibit exporting raw flow telemetry.

Cross-silo federated learning (FL) offers a natural architectural fit by exchanging model parameter updates rather than flow records. In security-critical NIDS deployments, however, standard federated averaging (`FedAvg`) exhibits four interrelated failure modes:

1. **Preprocessing Leakage:** Fitting categorical encoders or feature scalers on centralized or pooled samples leaks institutional protocol distributions and traffic baselines prior to training.
2. **Gradient and Membership Leakage:** Unprotected parameter updates remain vulnerable to Deep Leakage from Gradients (DLG) and membership inference attacks (MIA), while unamplified composition yields loose formal privacy bounds.
3. **Byzantine and Stealth Model Poisoning:** Standard coordinate averaging collapses under overt scaling attacks or stealth norm-bounded poisoning that matches honest update norms while inverting decision boundaries.
4. **Operational Non-Verifiability:** Without cryptographic update commitments, drop-tolerant masking, and tamper-evident aggregation logs, participating institutions cannot audit whether the coordinator aggregated only intact, verified updates.

To resolve these gaps jointly, we design, implement, and empirically evaluate **Qelvari (v2.5)**, an end-to-end cross-silo privacy-preserving federated intrusion detection mesh. Qelvari makes five concrete contributions:

1. **Zero-Leakage Federated Feature Preprocessing (`src/data_preprocessor.py`):** `FederatedFeatureTransformer` binds categorical flow attributes (`proto`, `service`, `state`) to fixed public RFC/IANA vocabularies (`PUBLIC_PROTOCOL_VOCAB`) and derives global $z$-score standardization parameters $(\mu, \sigma)$ strictly from additive per-silo sufficient statistics $(N_k, \sum x_{k,i}, \sum x_{k,i}^2)$ via `local_sufficient_stats()` and `fit_from_federated_stats()` with local per-silo median imputation. This supports both UNSW-NB15 (42 raw feature columns expanded to 68 transformed features, 10 attack/normal categories) and CICIDS2017 (78 official CICFlowMeter features, 15 categories) without sharing raw flow rows.
2. **Four Opacus-Compatible Tabular Backbones & Live `.pt` SOC Scanner (`src/models.py`):** Qelvari provides four `LayerNorm`-based PyTorch architectures: `MLPIDSModel` (`Deep MLP`), `ResNetIDSModel` (`1D ResNet`), `AttentionIDSModel` (an 8-token feature-attention transformer with $8 \times 8$ multi-head self-attention), and `AutoencoderIDSModel` (an unsupervised benign-only MSE anomaly detector calibrated at the 90th percentile). Persisted `.pt` checkpoints directly power live SOC CSV inference (`predict_flows_from_dataframe()`) with per-flow $z$-score anomaly signal attribution.
3. **Hook-Isolated Opacus DP-SGD, Subsampled RDP & Top-$k$ Sparsification (`src/privacy.py`):** `PrivacyEngineDP.train_with_opacus()` executes per-sample DP-SGD ($C = 1.0$) on a fresh `copy.deepcopy(model)` per round to eliminate `GradSampleModule` hook accumulation, paired with `_compute_rdp_epsilon()` for subsampled Gaussian Rényi Differential Privacy ($\varepsilon_{\text{RDP}}$) accounting over fractional and integer orders $\alpha \in [1.25, \dots, 128]$ at $\delta = 10^{-5}$. Updates are compressed via energy-conserving Top-$k$ sparsification (`sparsify_update()`, $\rho = 0.05$, rescaling $\|\widehat{W}^{(l)}\|_2 = \|W^{(l)}\|_2$) against DLG reconstruction, complemented by `LocalDPEngine.randomized_response_labels()` and Laplace logit perturbation (`defend_inference()`).
4. **Homomorphic Pedersen Commitments & Drop-Resilient `SecAgg+` (`src/privacy.py`, `src/server.py`):** `PedersenCommitment` supports both fast 256-bit blinded SHA-256 bindings (`commit()`, `verify()`) and RFC 3526 1536-bit MODP discrete-log homomorphic commitments $C(v, r) = g^v \cdot h^r \bmod p$ (`commit_homomorphic()`, `verify_homomorphic_sum()`), alongside optional 1024-bit Paillier homomorphic encryption (`HomomorphicEncryptionEngine`) over compact output-head vectors. `SecureAggregationEngine` implements pairwise zero-sum masking $(+s_{ij}, -s_{ij})$ with `aggregate_masked_surviving()` to recover exact unmasked averages across surviving honest silos whenever Byzantine outliers are dropped.
5. **Head-Aware Byzantine Consensus & SHA-256 Audit Ledger (`src/defenses.py`, `src/server.py`):** Via `_extract_head_and_full_vectors()` and `_head_cosine_outliers()`, Qelvari jointly inspects full-model parameter geometry and classifier output-head directional consensus across eight defenses (`Multi-Krum`, `FLAME`, `Cosine Similarity`, `Norm + Head Sign Guard`, `Client Reputation EMA`, `Adaptive Clip Norm`, `Coordinate Median`, and `Trimmed Mean`). Each round is sealed by `CentralFederatedServer` into a SHA-256 hash-chained `audit_log.json` verifiable via `verify_audit_log()`.

---

## II. Related Work & Market Gap Analysis

Collaborative intrusion detection spans four largely disconnected ecosystems: commercial cloud telemetry platforms, decentralized threat intelligence exchanges, general-purpose FL runtimes, and academic privacy-preserving or Byzantine-robust FL protocols.

### A. Commercial Cloud SIEM/NDR vs. Decentralized Static CTI Feeds

Commercial cloud-native Security Information and Event Management (SIEM), Endpoint Detection and Response (EDR), and Network Detection and Response (NDR) platforms—such as CrowdStrike Falcon, Microsoft Sentinel, and Splunk ES—deliver mature SOC triage and cross-customer threat visibility, but depend on centralizing raw NetFlow records, packet metadata, or endpoint logs in a vendor cloud. For regulated cross-silo consortia spanning `Client 1 - Bank` through `Client 5 - Cloud Provider`, centralizing unredacted telemetry creates severe data-sovereignty, compliance, and lateral-exfiltration exposure.

Conversely, decentralized Cyber Threat Intelligence (CTI) exchanges such as MISP, Filigran OpenCTI, and STIX/TAXII preserve raw telemetry locality by sharing static observables (IP addresses, file hashes, domains, and behavioral indicators). While effective for known indicators, static CTI feeds cannot collaboratively optimize deep tabular decision boundaries across heterogeneous institutional traffic, leaving participants vulnerable to polymorphic attacks and zero-day anomalies lacking prior signatures. Qelvari bridges this gap by training shared neural detectors without exporting raw flows while exposing an operational SOC inference console (`app/main.py` via `predict_flows_from_dataframe()`).

### B. General-Purpose FL Runtimes & Open-Source FL-IDS Prototypes

General-purpose enterprise FL frameworks—including Flower (`flwr`), NVIDIA FLARE, Intel OpenFL, Substra, and WeBank FATE—provide multi-node orchestration and transport abstractions, yet remain domain-agnostic. They do not enforce zero-leakage tabular flow preprocessing, nor do they ship integrated NIDS backbones, head-aware poisoning defenses, and tamper-evident SOC audit ledgers. FATE emphasizes heavy cryptographic stacks with high latency on deep multi-class classifiers, whereas Flower offers lightweight gRPC transport that Qelvari leverages directly in `src/flower_federation.py` (`docker-compose.multinode.yml`).

Existing open-source FL-IDS prototypes—such as `oqadiSAK/fl-ids`, `gpecherle/federated-iiot-ids`, and `flwrlabs/opacus-fl`—demonstrate baseline feasibility on benchmark traffic corpora, but typically apply centralized dataset normalization prior to client partitioning, omit drop-resilient secure aggregation and cryptographic update commitments, lack unsupervised zero-day autoencoding, and omit tight subsampled $\varepsilon_{\text{RDP}}$ accounting or anti-poisoning head screening.

### C. Academic FL-IDS Studies & Cryptographic/Byzantine FL Protocols

Federated Averaging (`FedAvg`) [1] established decentralized optimization across non-pooled clients, but remains vulnerable to gradient inversion via Deep Leakage from Gradients (DLG) [12] and single-client Byzantine poisoning. To prevent update inspection, `SecAgg` [2] and `SecAgg+` [3] mask client gradients using pairwise additive shares, yet standard secure aggregation blinds the coordinator to malicious updates. `RoFL` [4] addresses this tension via zero-knowledge norm-bound proofs over encrypted updates, while `ELSA` [5] enforces robustness across two non-colluding servers. Although cryptographically strong, both systems require specialized ZKP circuits or dual-server trust topologies and omit tabular preprocessing, per-sample Opacus $\varepsilon_{\text{RDP}}$ calibration, and classifier-head directional screening. Qelvari pairs drop-resilient `SecAgg+` masking (`aggregate_masked_surviving()`) with RFC 3526 1536-bit MODP `PedersenCommitment` norm verification and optional 1024-bit Paillier HE under a clearly bounded single-coordinator model.

On the Byzantine robustness axis, `Krum` and `Multi-Krum` [8] filter updates by Euclidean neighborhood distance, and `Coordinate Median` and `Trimmed Mean` [9] filter coordinate-wise outliers. Because stealth adversaries can match honest $\ell_2$ norms, `FLTrust` [7] anchors updates using directional cosine similarity, and `FLAME` [6] combines HDBSCAN-style cosine clustering, adaptive median norm clipping, and server-side differential privacy noise to mitigate backdoors. Qelvari implements these defenses in `src/defenses.py` and augments them with `_extract_head_and_full_vectors()` and `_head_cosine_outliers()` to catch classifier-head inversion even when backbone norms appear benign.

For formal differential privacy, Mironov's Rényi Differential Privacy (RDP) [10] and PyTorch's `Opacus` [11] tighten composition relative to naive linear bounds. Qelvari resolves multi-round `GradSampleModule` hook stacking via per-round `copy.deepcopy(model)` isolation and tracks tight subsampled $\varepsilon_{\text{RDP}}$ via `_compute_rdp_epsilon()` alongside energy-preserving Top-$k$ sparsification (`sparsify_update()`) against DLG [12]. Prior academic FL-IDS systems—including `DÏoT` [13] and recent IoT and next-generation network evaluations and surveys [14]–[16] on `UNSW-NB15` [17] and `CICIDS2017` [18]—achieve comparable ~91–92% detection accuracy, but routinely fit scalers globally before partitioning and omit verifiable cryptographic commitments and hash-chained aggregation ledgers.

### D. Comparative Gap Analysis

Table I summarizes the architectural capabilities across commercial systems, FL frameworks, cryptographic protocols, and academic FL-IDS work relative to Qelvari (v2.5).

**Table I: Comparative Gap Analysis Across Commercial, Framework, and Academic Systems**

| System / Category | Zero-Leakage Flow Scaling | Per-Sample Tight $\varepsilon_{\text{RDP}}$ | Drop-Resilient `SecAgg+` & Commitments | Head-Aware Byzantine Defense | Operational SOC / Audit Chain |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Commercial Cloud SIEM/NDR (Falcon, Sentinel, Splunk ES) | ✗ (Centralizes raw logs) | ✗ | ✗ | ✗ | ✓ (Vendor-hosted SOC) |
| Static CTI Exchanges (MISP, OpenCTI, STIX/TAXII) | N/A (No ML training) | ✗ | ✗ | ✗ | Partial (IoC feeds only) |
| Enterprise FL Runtimes (Flower, FLARE, OpenFL, Substra, FATE) | ✗ | Partial (Manual plugins) | Partial (`SecAgg`/HE in select stacks) | Partial (Generic norms/Krum) | ✗ |
| Open-Source FL-IDS (`fl-ids`, `federated-iiot-ids`, `opacus-fl`) | ✗ (Pre-split scaling) | Partial (Basic Opacus) | ✗ | ✗ | ✗ |
| Cryptographic Robust FL (`SecAgg+` [3], `RoFL` [4], `ELSA` [5]) | ✗ | ✗ (Server/DP optional) | ✓ (ZKP or 2-server bounds) | Partial ($\ell_2$/norm bounds) | ✗ |
| Byzantine FL & FL-IDS (`FLAME` [6], `FLTrust` [7], `DÏoT` [13], [16]) | ✗ | ✗ / Heuristic | ✗ | Partial (Full-vector cosine/cluster) | ✗ |
| **Qelvari (v2.5)** | **✓** | **✓** | **✓** | **✓** | **✓** |

---

## III. System Architecture, Threat Model & Zero-Leakage Preprocessing

### A. Cross-Silo Mesh Topology & Dual Execution Plane

Qelvari (v2.5) connects $K = 5$ sovereign institutional participants modeled in `src/client.py` via `InstitutionalSuperNode`: `Client 1 - Bank`, `Client 2 - Hospital`, `Client 3 - Enterprise`, `Client 4 - Government`, and `Client 5 - Cloud Provider`. Each silo retains exclusive custody of raw packet/flow telemetry and ground-truth labels, exchanging only committed, differentially private, pairwise-masked parameter updates with `CentralFederatedServer` (`src/server.py`).

```mermaid
flowchart LR
    S1["1. Local Silo Sufficient Stats (N_k, S1_k, S2_k)"] --> S2["2. Opacus DP-SGD + Top-k (C=1.0, rho=0.05)"]
    S2 --> S3["3. Pedersen + SecAgg+ Masking (1536-bit MODP, +/-s_ij)"]
    S3 --> S4["4. Head-Aware Byzantine Screening + Mask Recovery"]
    S4 --> S5["5. Global .pt + SHA-256 Merkle Block"]
```

To decouple distributed federation from interactive security operations, Qelvari operates across two compatible planes:
1. **Distributed Federation Plane (`src/flower_federation.py`):** Executes multi-container federation over Flower (`flwr`) gRPC channels (`docker-compose.multinode.yml`), paired with a deterministic single-process benchmark harness (`src/federated_runner.py`) for reproducible ablations.
2. **Control & Inference Plane (`app/main.py`):** Serves a FastAPI backend on Vercel Fluid Compute (`https://qelvari.vercel.app`), pairing an interactive Three.js 3D consensus console with a live SOC flow scanner (`predict_flows_from_dataframe()` in `src/models.py`) backed by `.pt` checkpoints. Every aggregation round appends a tamper-evident block to a SHA-256 hash-chained audit ledger (`audit_log.json`), whose continuity is verified via `CentralFederatedServer.verify_audit_log()`.

### B. Threat Model & Verification Trust Boundary

We consider a dual-adversary threat model spanning passive inference eavesdroppers and active Byzantine insiders across $K = 5$ silos, where at most $f < K/2$ silos ($f = 1$ in our five-silo evaluation) may be compromised:

1. **Passive Inference Eavesdroppers:** An honest-but-curious coordinator or network observer inspecting shared parameter updates $\Delta W_k^{(t)}$ or inference outputs attempts either:
   - **Deep Leakage from Gradients (DLG):** Reconstructing local NetFlow feature vectors from parameter updates [12].
   - **Membership Inference Attacks (MIA):** Inferring training-set membership in silo $k$'s dataset $\mathcal{D}_k$ from updates or confidence logits.
2. **Active Byzantine Insiders (`src/attacks.py`):** Up to $f = 1$ compromised SuperNode executes one of four poisoning strategies:
   - `model_scaling`: Amplified sign inversion ($\Delta W_{\text{adv}} = -25 \cdot \Delta W$) designed to overwhelm naive coordinate averaging.
   - `adaptive_poisoning`: Stealth norm-bounded sign-flipping ($\Delta W_{\text{adv}} = -C \cdot \Delta W / \|\Delta W\|_2$, with $C = 1.0$) matching the honest clipping bound to evade magnitude-only filters.
   - `label_flipping`: Local data poisoning inverting ground-truth benign and attack labels prior to local optimization (`flip_rate = 0.95`).
   - `backdoor`: Targeted trigger injection stamping `trigger_value = 4.5` onto features `(0, 1, 2)` of 55% of malicious flows inside the compromised silo while relabeling them to benign (`0`), evaluated via Backdoor Attack Success Rate (`ASR`)—the fraction of genuinely malicious test flows ($y > 0$) misclassified as benign (`0`) when carrying the trigger.

**Single-Coordinator Verification Trust Boundary:** Unlike dual-server MPC protocols such as `ELSA` [5] or non-interactive zero-knowledge range-proof frameworks such as `RoFL` [4], Qelvari adopts a **single-coordinator verification model**. `PedersenCommitment` binds each client's submitted update $\ell_2$ norm before aggregation, and `SecureAggregationEngine` (`SecAgg+`) cancels pairwise masks across surviving honest silos via `aggregate_masked_surviving()`. However, because Qelvari's geometric Byzantine defenses (`src/defenses.py`) screen individual client vectors and classifier heads at `CentralFederatedServer`, Qelvari guarantees that the coordinator **never receives raw flow telemetry** $\mathcal{D}_k$, while trusting the coordinator to execute update-level Byzantine screening faithfully rather than attempting gradient inversion on clipped ($C = 1.0$), DP-noised ($\sigma$), and Top-$k$ sparsified ($\rho = 0.05$) updates.

### C. Zero-Leakage Federated Preprocessing (`FederatedFeatureTransformer`)

Centralized standardization leaks institutional protocol vocabularies and traffic distributions before model training begins. `FederatedFeatureTransformer` (`src/data_preprocessor.py`) eliminates raw cross-silo exposure through public schema binding and additive sufficient statistics:

1. **Public RFC/IANA Categorical Encoding:** Categorical protocol fields (`proto`, `service`, `state`) are one-hot encoded locally using `PUBLIC_PROTOCOL_VOCAB` (derived solely from RFC and IANA protocol specifications: 9 `proto`, 12 `service`, and 8 `state` tokens), with unseen categories ignored. Zero private categorical strings leave any silo.
2. **Local Imputation & Additive Sufficient Statistics:** For numerical features $X_k \in \mathbb{R}^{N_k \times d_{\text{num}}}$ in silo $k$, missing entries are imputed locally with silo $k$'s per-column medians (zero fallback). Each silo invokes `local_sufficient_stats()` and transmits only the three-tuple:
   $$\mathcal{S}_k = \left(N_k,\; S_k^1,\; S_k^2\right), \quad S_k^1 = \sum_{i=1}^{N_k} x_{k,i}, \quad S_k^2 = \sum_{i=1}^{N_k} x_{k,i} \odot x_{k,i}.$$
3. **Exact Global Standardization:** Via `fit_from_federated_stats()`, `CentralFederatedServer` aggregates $\mathcal{S}_k$ across all $K$ silos to compute exact global moments without inspecting raw records:
   $$N = \sum_{k=1}^{K} N_k, \qquad \mu = \frac{1}{N} \sum_{k=1}^{K} S_k^1, \qquad \sigma_{\text{feat}} = \sqrt{\max\!\left(\frac{1}{N} \sum_{k=1}^{K} S_k^2 - \mu \odot \mu,\; 10^{-8}\right)}.$$
   Each silo then computes $\tilde{x}_{k,i} = (x_{k,i} - \mu) \oslash \sigma_{\text{feat}}$ locally and concatenates its public one-hot vector. On UNSW-NB15, this maps 42 raw feature columns (39 numerical plus 3 categorical) into **68 standardized features** (supporting 2-class or 10-class targets); on CICIDS2017, it standardizes all **78 official CICFlowMeter features** (supporting 2-class or 15-class targets).

### D. Tabular Intrusion Detection Backbones

All four PyTorch architectures in `src/models.py` substitute `LayerNorm` for `BatchNorm` so per-sample gradients remain independent across mini-batch elements under Opacus DP-SGD:
- **`MLPIDSModel` (`Deep MLP`):** A four-stage feed-forward classifier ($d_{\text{in}} \rightarrow 128 \rightarrow 64 \rightarrow 32 \rightarrow C_{\text{cls}}$) with `LayerNorm`, `LeakyReLU(0.1)`, and `Dropout`.
- **`ResNetIDSModel` (`1D ResNet`):** Projects tabular flows into a 128-dimensional latent space followed by two residual skip blocks (`ResidualBlock`) and a two-layer classification head ($128 \rightarrow 64 \rightarrow C_{\text{cls}}$), stabilizing gradient norms under DP noise.
- **`AttentionIDSModel` (`8-Token Attention`):** Tokenizes each input flow into $T = 8$ subspace tokens of dimension $32$, computes 4-head scaled dot-product self-attention yielding an $8 \times 8$ inter-token attention matrix using pure `Linear`/`LayerNorm` primitives, and classifies via a flattened two-layer head ($256 \rightarrow 64 \rightarrow C_{\text{cls}}$).
- **`AutoencoderIDSModel` (`Zero-Day Autoencoder`):** An unsupervised symmetric bottleneck autoencoder ($d_{\text{in}} \rightarrow 64 \rightarrow 32 \rightarrow 16 \rightarrow 32 \rightarrow 64 \rightarrow d_{\text{in}}$) trained exclusively on benign flows ($y = 0$) via MSE reconstruction loss. During local training (`train_epoch()`), each silo updates a persistent `anomaly_threshold` buffer to the **90th percentile** (`torch.quantile(..., 0.90)`, floored at `0.05`) of benign reconstruction errors; threshold deltas aggregate across rounds in `state_dict` so zero-day detection operates without attack labels.

Trained `.pt` checkpoints are loaded directly by `predict_flows_from_dataframe()` (`src/models.py`) for live SOC CSV scoring with per-flow $z$-score primary anomaly attribution. Clean 3-round, 5-silo benchmark results for all four backbones appear in Section V.B (Table II).

---

## IV. Privacy Engine, Verifiable SecAgg+ & Head-Aware Byzantine Consensus

### A. Per-Sample DP-SGD, Hook Isolation & Subsampled Rényi DP Accounting

To guarantee record-level differential privacy against gradient inversion and membership inference, `PrivacyEngineDP` (`src/privacy.py`) enforces per-sample DP-SGD via Opacus `PrivacyEngine`. In each federated round, `train_with_opacus()` wraps `GradSampleModule` around an isolated `copy.deepcopy(model)` prior to binding the optimizer and `DataLoader`, then copies the unwrapped state back to the silo model upon completion. This isolation prevents Opacus forward/backward autograd hooks from accumulating across federated rounds.

For mini-batch size $B$ and silo size $N_k$ (sampling rate $q = \min(1.0, B / N_k)$), each per-sample gradient $g_i$ is clipped to $\ell_2$ norm $C = 1.0$ (`clipping_norm`) and perturbed by isotropic Gaussian noise calibrated to $\sigma$ (`noise_multiplier`):
$$\bar{g} = \frac{1}{B} \left( \sum_{i \in \mathcal{B}} g_i \cdot \min\!\left(1,\, \frac{C}{\|g_i\|_2}\right) + \mathcal{N}\!\left(0,\, \sigma^2 C^2 I\right) \right).$$
Note that `train_with_opacus()` configures `poisson_sampling=False` on the `DataLoader` for deterministic batch iteration (with an internal floor `max(0.65, sigma)` when $\sigma < 0.5$, inactive across our evaluated sweep $\sigma \in [0.50, 1.30]$), while cumulative privacy expenditure over $T_{\text{steps}}$ local DP-SGD steps is accounted via `_compute_rdp_epsilon()` using Opacus's subsampled Gaussian `RDPAccountant` at rate $q = B / N_k$ across 16 fractional and integer Rényi orders [10], [11]:
$$\alpha \in \{1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0, 128.0\}.$$
The accumulated RDP curve is converted to $(\varepsilon_{\text{RDP}}, \delta)$-DP at $\delta = 10^{-5}$ via optimal order minimization:
$$\varepsilon_{\text{RDP}}(\delta) = \min_{\alpha} \left( \text{RDP}(\alpha) + \frac{\ln(1/\delta)}{\alpha - 1} \right).$$
Including fractional orders in $[1.25, 2.5]$ tightens the conversion bound relative to integer-only grids and dramatically improves upon the unamplified linear composition reference $\varepsilon_{\text{lin}}$ (`epsilon` in `PrivacyEngineDP`), as quantified in Section V.D (Table IV).

### B. Energy-Conserving Top-$k$ Sparsification, Local DP & MIA Output Defense

To further suppress gradient-inversion and confidence-leakage vectors, Qelvari layers three mechanisms in `src/privacy.py`:

1. **L2-Energy-Conserving Top-$k$ Sparsification (`sparsify_update()`):** With `sparsity_ratio` $\rho = 0.05$, Qelvari retains only the top 5% magnitude coordinates globally across floating-point weight matrices (excluding biases, normalization parameters, and `anomaly_threshold` buffers) to defeat DLG reconstruction [12]. Rather than attenuating update step sizes by zeroing 95% of entries naively, each sparse layer tensor $W_{\text{sparse}}^{(l)}$ is rescaled to conserve its original layer $\ell_2$ norm:
   $$\widehat{W}^{(l)} = W_{\text{sparse}}^{(l)} \cdot \frac{\|W^{(l)}\|_2}{\|W_{\text{sparse}}^{(l)}\|_2}, \quad \|\widehat{W}^{(l)}\|_2 = \|W^{(l)}\|_2.$$
2. **Local Differential Privacy (`LocalDPEngine.randomized_response_labels()`):** Applies Warner's symmetric $k$-ary Randomized Response to local training labels prior to optimization. For $k \ge 2$ classes and local budget $\varepsilon_{\text{local}}$, each label $y$ is retained with probability $p = \frac{e^{\varepsilon_{\text{local}}}}{e^{\varepsilon_{\text{local}}} + k - 1}$ and reassigned uniformly among the remaining $k - 1$ classes otherwise (inverting $1 - y$ for $k = 2$).
3. **Laplace MIA Prediction Defense (`PrivacyEngineDP.defend_inference()`):** At inference time, prediction logits $z$ are perturbed by i.i.d. zero-mean Laplace noise scaled to batch logit sensitivity $\Delta_z = \max(z) - \min(z)$:
   $$\tilde{z} = z + \text{Laplace}\!\left(0,\, \frac{\Delta_z}{\varepsilon_{\text{local}}}\right),$$
   bounding confidence-score leakage exploited by black-box Membership Inference Attacks.

### C. Verifiable Pedersen Commitments, Drop-Resilient `SecAgg+` & Paillier HE

Qelvari integrates cryptographic commitment checking with drop-resilient masked aggregation across three primitives in `src/privacy.py` and `src/server.py`:

1. **Dual-Mode `PedersenCommitment`:** Each silo commits to its post-DP update $\ell_2$ norm $v_i$ prior to transmission. First, `commit()` / `verify()` computes a 256-bit blinded binding digest $\text{SHA256}(\text{bytes}(v_i) \,\|\, r_i^{\text{bytes}})$ with $r_i^{\text{bytes}} \in \{0,1\}^{256}$ to detect single-client tampering. Second, `commit_homomorphic()` / `verify_homomorphic_sum()` instantiates discrete-log Pedersen commitments in the **RFC 3526 1536-bit MODP safe prime group** $\mathbb{Z}_p^*$ ($p = 2q + 1$) with generator $g = 2$ and independent nothing-up-my-sleeve generator $h = \text{SHA256}(\texttt{"QELVARI-PEDERSEN-H"})^2 \bmod p$:
   $$C(v_i, r_i) = g^{\lfloor v_i \cdot 10^6 \rceil} \cdot h^{r_i} \bmod p.$$
   By multiplicative homomorphism, `CentralFederatedServer` verifies the aggregate norm across participating silos without opening individual scalar values:
   $$\prod_{i} C(v_i, r_i) \equiv g^{\sum_i \lfloor v_i \cdot 10^6 \rceil} \cdot h^{\sum_i r_i} \equiv C\!\left(\sum_i v_i,\, \sum_i r_i\right) \pmod p.$$
2. **Drop-Resilient Pairwise Masking (`SecureAggregationEngine` / `SecAgg+`):** For every active silo pair $(i < j)$, shared zero-sum tensor masks $(+s_{ij}, -s_{ij})$ mask each client's weighted update $u_i = w_i \Delta W_i$:
   $$\tilde{u}_i = u_i + \sum_{j > i} s_{ij} - \sum_{j < i} s_{ij}.$$
   When Byzantine screening rejects a compromised subset $\mathcal{R} \subset \{1, \dots, K\}$ and retains surviving honest silos $\mathcal{S} = \{1, \dots, K\} \setminus \mathcal{R}$, `aggregate_masked_surviving()` requests only the pairwise shares $s_{ij}$ bridging $\mathcal{S}$ and $\mathcal{R}$:
   $$\sum_{i \in \mathcal{S}} \tilde{u}_i - \sum_{\substack{i \in \mathcal{S},\, j \in \mathcal{R} \\ i < j}} s_{ij} + \sum_{\substack{i \in \mathcal{S},\, j \in \mathcal{R} \\ j < i}} s_{ij} = \sum_{i \in \mathcal{S}} u_i,$$
   normalizing by $\sum_{i \in \mathcal{S}} w_i$ to recover the exact honest weighted average while keeping all intra-$\mathcal{S}$ pairwise masks intact.
3. **Optional Paillier Homomorphic Encryption (`HomomorphicEncryptionEngine`):** When enabled (`paillier_enabled=True`), Qelvari applies 1024-bit Paillier additive homomorphic encryption (`phe`) selectively to the final compact floating-point output vector ($\le 64$ elements, i.e., classifier output bias), summing encrypted coordinates homomorphically prior to decryption without encrypting high-dimensional backbone tensors.

### D. Joint Full-Vector & Classifier-Head Byzantine Consensus

Standard Byzantine filters that inspect only global update $\ell_2$ norms $\|\Delta W_i\|_2$ fail against stealth `adaptive_poisoning` (which rescales $-\Delta W_i$ to match $C = 1.0$) and `label_flipping` (where early representation layers maintain near-honest magnitudes while the output head inverts class predictions). To close this evasion gap, `src/defenses.py` introduces `_extract_head_and_full_vectors()` and `_head_cosine_outliers()`.

For each silo $i$, `_extract_head_and_full_vectors()` constructs the full flattened parameter vector $v_i^{\text{full}} \in \mathbb{R}^{d_{\text{full}}}$ (excluding `threshold` buffers) alongside the terminal classifier output-head vector $v_i^{\text{head}} \in \mathbb{R}^{d_{\text{head}}}$ (the final floating-point weight/bias pair in `state_dict` order). `_head_cosine_outliers()` scores each silo's directional alignment against the coordinate-wise median head consensus $\bar{v}^{\text{head}} = \text{med}_j(v_j^{\text{head}})$:
$$\cos_{\text{head}}(i) = \frac{\langle v_i^{\text{head}},\, \bar{v}^{\text{head}} \rangle}{\|v_i^{\text{head}}\|_2 \, \|\bar{v}^{\text{head}}\|_2},$$
flagging updates whose output head opposes consensus ($\cos_{\text{head}}(i) < \tau$). This joint representation drives Qelvari's eight defense strategies in `src/defenses.py` and `src/server.py`:

- **`Multi-Krum` (`multi_krum`):** Forms a dimension-balanced joint vector $z_i = \big[v_i^{\text{full}} \;\big\|\; \sqrt{d_{\text{full}} / d_{\text{head}}}\, v_i^{\text{head}}\big]$ so head-layer inversions carry equal geometric weight to backbone parameters, then averages the $K - f$ updates minimizing the sum of squared Euclidean distances to their $K - f - 2$ nearest neighbors ($f = 1$).
- **`FLAME` (`flame`):** Computes pairwise cosine distances over concatenated unit-normalized vectors $\big[\hat{v}_i^{\text{full}} \,\|\, \hat{v}_i^{\text{head}}\big]$, isolates the dominant honest cluster via adaptive DBSCAN ($\varepsilon_{\text{DBSCAN}} = \text{clip}(P_{60}(D_{\text{cos}}), 0.35, 0.85)$, `min_samples` $= \max(2, \lfloor K/2 \rfloor)$, with median-cosine fallback), rejects extreme magnitude spikes exceeding $2.5\times$ the median $\ell_2$ norm, clips accepted updates to the median norm, and adds calibrated server-side Gaussian noise ($\sigma_{\text{srv}} = 0.001 \cdot \text{med}(\|v_j^{\text{full}}\|_2)$).
- **`Cosine Similarity` (`cosine_similarity`):** Filters any silo whose worst-case alignment $\min(\cos_{\text{full}}(i), \cos_{\text{head}}(i)) < 0$ or whose $\ell_2$ norm exceeds $2.5\times$ the median norm.
- **`Norm + Head Sign Guard` (`norm_clipping`):** Enforces an upper norm bound of $1.4\times$ the median norm (floored at $0.5$) jointly with `_head_cosine_outliers()` ($\tau = -0.05$, active for $K \ge 4$), eliminating stealth norm-bounded sign flips.
- **Additional Robust Aggregators:** `Client Reputation EMA` (`reputation`, server decay $0.85$ with $0.25\times$ trust penalty on negative cosine alignment), `Adaptive Clip Norm` (`adaptive_clipping`, multiplier $1.3$), `Coordinate Median` (`coordinate_median`), and `Trimmed Mean` (`trimmed_mean`, $\text{trim\_ratio} = 0.20$).

Empirical evaluations of these defenses against active poisoning appear in Section V.C (Table III).

---

## V. Experimental Evaluation & Security Ablations

### A. Experimental Protocol & Federated Testbed

All experiments are executed deterministically through `src/federated_runner.py` across $K = 5$ institutional silos (`Client 1 - Bank` through `Client 5 - Cloud Provider`) coordinated by `CentralFederatedServer` (`src/server.py`) over **3 federated rounds** with **2 local epochs** per round (`lr = 0.002`, batch size $B = 64$). Using `src/dataset_downloader.py`—which supports automatic ingestion of external raw CSVs alongside calibrated schema-accurate 15,000-flow benchmark splits—each benchmark allocates **10,500 training flows** uniformly across the five silos (**2,100 flows per silo**) and evaluates global consensus at Round 3 on a **4,500-flow held-out test set** under binary intrusion classification (`Normal` vs. `Attack`), while `FederatedFeatureTransformer` (`src/data_preprocessor.py`) enforces zero-leakage preprocessing (68 transformed features on UNSW-NB15; 78 official CICFlowMeter features on CICIDS2017). Unless disabled (as in unsupervised `AutoencoderIDSModel`), Opacus per-sample DP-SGD is configured with $C = 1.0$, default $\sigma = 0.65$, and $\delta = 10^{-5}$.

### B. Neural Backbone & Cross-Dataset Benchmark

Table II evaluates all four PyTorch architectures in `src/models.py` under benign conditions (`attack_type="none"`) with `multi_krum` ($f = 1$) and `SecAgg+` enabled.

**Table II: Neural Backbone & Cross-Dataset Benchmark (Round 3, $K = 5$, 2 Local Epochs, `multi_krum`, `attack_type="none"`, $\delta = 10^{-5}$)**

| Configuration | Accuracy | Precision | F1 | ROC-AUC | FPR | Tight $\varepsilon_{\text{RDP}}$ | Linear $\varepsilon_{\text{lin}}$ | Flagged Silo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `UNSW-NB15 + Deep MLP` | 0.9191 | 0.9197 | 0.9193 | 0.9358 | 0.0761 | 9.5303 | 40.3749 | `Client 3 - Enterprise` |
| `UNSW-NB15 + 1D ResNet` | 0.9191 | 0.9196 | 0.9193 | 0.9380 | 0.0758 | 9.5303 | 40.3749 | `Client 5 - Cloud Provider` |
| `UNSW-NB15 + 8-Token Attention` | 0.9191 | 0.9197 | 0.9193 | 0.9412 | 0.0761 | 9.5303 | 40.3749 | `Client 5 - Cloud Provider` |
| `UNSW-NB15 + Zero-Day Autoencoder` | 0.9102 | 0.9117 | 0.9106 | 0.9405 | 0.0916 | 0.0000 | 0.0000 | `Client 2 - Hospital` |
| `CICIDS2017 + 1D ResNet` | 0.9187 | 0.9199 | 0.9190 | 0.9129 | 0.0745 | 9.5303 | 40.3749 | `Client 1 - Bank` |

Three empirical findings emerge from Table II:

1. **Architecture Parity & Discriminative Separation:** All three supervised backbones attain `0.9191` accuracy and `0.9193` F1 on UNSW-NB15 (`[[2500, 206], [158, 1636]]` for `MLPIDSModel` and `AttentionIDSModel`; `[[2501, 205], [159, 1635]]` for `ResNetIDSModel`). `AttentionIDSModel` achieves the highest class separation at **0.9412 ROC-AUC** (loss `0.3954` vs. `0.3877` for `MLPIDSModel` and `0.4262` for `ResNetIDSModel`). On the 78-feature CICIDS2017 benchmark, `ResNetIDSModel` maintains **0.9187** accuracy, `0.9199` precision, `0.9190` F1, `0.9129` ROC-AUC, and the lowest false-positive rate at **0.0745 FPR** (`[[2697, 217], [149, 1437]]`).
2. **Unsupervised Zero-Day Detection:** Trained exclusively on benign traffic with 90th-percentile MSE threshold calibration and zero attack labels ($\varepsilon_{\text{RDP}} = 0.0000$), `AutoencoderIDSModel` achieves **0.9102** accuracy, `0.9106` F1, and **0.9405 ROC-AUC** (`[[2458, 248], [156, 1638]]`), trailing supervised DP models by less than 0.9 percentage points in accuracy.
3. **Conservative `f = 1` Trimming in Benign Rounds:** Because `multi_krum` assumes $f = 1$ Byzantine participant among $K = 5$ silos, it conservatively excludes the single highest-distance honest silo per round (`Client 3 - Enterprise`, `Client 5 - Cloud Provider`, `Client 2 - Hospital`, or `Client 1 - Bank`). Drop-resilient `SecAgg+` (`aggregate_masked_surviving()`) recovers exact unmasked averages from the remaining four silos, sustaining ~91.9% supervised accuracy.

### C. Adversarial Red-Team & Byzantine Defense Matrix

Table III evaluates single-silo poisoning injected at `Client 3 - Enterprise` (`compromised_client_id = 2`) during `UNSW-NB15 + ResNetIDSModel` training ($\sigma = 0.65$, $C = 1.0$, $\varepsilon_{\text{RDP}} = 9.5303$, $\delta = 10^{-5}$), comparing undefended `FedAvg` against Qelvari's head-aware defenses.

**Table III: Adversarial Attack vs. Byzantine Defense Matrix (Round 3, `UNSW-NB15`, `ResNetIDSModel`, $\sigma = 0.65$, $C = 1.0$)**

| Scenario (Attack vs. Defense) | Accuracy | Precision | F1 | ROC-AUC | FPR | Backdoor `ASR` | Flagged Silo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Model Scaling (-25x) vs FedAvg` | 0.6013 | 0.3616 | 0.4516 | 0.0692 | 0.0000 | 0.0000 | `None` |
| `Model Scaling (-25x) vs Multi-Krum` | **0.9191** | **0.9197** | **0.9193** | **0.9381** | 0.0761 | 0.0000 | `Client 3 - Enterprise` |
| `Adaptive Norm Poisoning vs FedAvg` | 0.4767 | 0.7399 | 0.3842 | 0.8896 | 0.8622 | 0.0000 | `None` |
| `Adaptive Norm Poisoning vs Norm+Head Guard` | **0.9193** | **0.9199** | **0.9195** | **0.9426** | **0.0761** | 0.0000 | `Client 3 - Enterprise` |
| `Label Flipping vs FedAvg` | 0.9180 | 0.9186 | 0.9182 | 0.9371 | 0.0776 | 0.0000 | `None` |
| `Label Flipping vs FLAME` | **0.9191** | **0.9197** | **0.9193** | **0.9393** | **0.0761** | 0.0000 | `Client 3 - Enterprise` |
| `Targeted Backdoor vs FedAvg` | 0.9191 | 0.9196 | 0.9193 | 0.9399 | 0.0758 | 0.2146 | `None` |
| `Targeted Backdoor vs FLAME` | 0.9189 | 0.9194 | 0.9191 | 0.9389 | 0.0761 | **0.1076** | `None` |

The security ablations in Table III highlight four operational behaviors:

- **Catastrophic Model Scaling (`model_scaling`, $-25\times$):** Under `FedAvg`, a single $-25\times$ scaled update induces majority-class collapse (`[[2706, 0], [1794, 0]]`), degrading accuracy to **0.6013**, precision to `0.3616`, F1 to `0.4516`, and ROC-AUC to **0.0692** (loss `4.9273`). `Multi-Krum` deterministically isolates `Client 3 - Enterprise` and restores **0.9191** accuracy, `0.9197` precision, `0.9193` F1, and **0.9381 ROC-AUC** (loss `0.4209`).
- **Stealth Norm-Bounded Adaptive Poisoning (`adaptive_poisoning`):** Rescaling $-\Delta W$ to match $C = 1.0$ causes `FedAvg` to invert predictions (`[[373, 2333], [22, 1772]]`), collapsing accuracy to **0.4767** (`0.3842` F1, loss `1.0813`) and spiking false alarms to **0.8622 FPR**. Jointly checking $\ell_2$ norm and classifier-head cosine alignment (`Norm + Head Sign Guard`, `norm_clipping`) flags `Client 3 - Enterprise` and restores **0.9193** accuracy, `0.9199` precision, `0.9195` F1, **0.9426 ROC-AUC**, and **0.0761 FPR** (loss `0.4095`).
- **Data-Plane Label Flipping (`label_flipping`):** Even when 4-to-1 majority averaging leaves `FedAvg` at `0.9180` accuracy (`0.0776` FPR), `FLAME` explicitly flags and excludes `Client 3 - Enterprise`, recovering `0.9191` accuracy, `0.9197` precision, `0.9393` ROC-AUC, and `0.0761` FPR.
- **Targeted Backdoor Injection (`backdoor`, `trigger_value = 4.5`):** Under `FedAvg`, clean-flow metrics remain intact (`0.9191` accuracy, `0.9399` ROC-AUC) while implanting a **0.2146** Backdoor `ASR`. `FLAME` reduces Backdoor `ASR` nearly twofold—from **0.2146 to 0.1076**—while retaining **0.9189** clean accuracy and `0.9389` ROC-AUC. Because `FLAME` reports `Flagged Silo = None` at Round 3, this reduction arises from cosine clustering paired with median norm clipping and server-side Gaussian DP smoothing rather than hard silo exclusion.

### D. Privacy-Utility Trade-Off: Subsampled Rényi DP & Top-$k$ Sparsification

Table IV evaluates `ResNetIDSModel` on UNSW-NB15 (`multi_krum`, `attack_type="none"`, $C = 1.0$, $\delta = 10^{-5}$) across $\sigma \in \{0.50, 0.65, 0.95, 1.30\}$ and combined Top-$k$ sparsification ($\rho = 0.05$).

**Table IV: Privacy-Utility Trade-off (Round 3, `UNSW-NB15`, `ResNetIDSModel`, `multi_krum`, $C = 1.0$, $\delta = 10^{-5}$)**

| Privacy Configuration | Accuracy | Precision | F1 | ROC-AUC | FPR | Loss | Tight $\varepsilon_{\text{RDP}}$ | Linear $\varepsilon_{\text{lin}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Opacus sigma = 0.50 (Dense)` | 0.9191 | 0.9197 | 0.9193 | 0.9380 | 0.0761 | 0.4090 | 19.6088 | 52.6741 |
| `Opacus sigma = 0.65 (Dense)` | 0.9191 | 0.9196 | 0.9193 | 0.9387 | 0.0758 | 0.4191 | 9.5303 | 40.3749 |
| `Opacus sigma = 0.95 (Dense)` | 0.9182 | 0.9188 | 0.9184 | 0.9403 | 0.0772 | 0.4271 | 4.0204 | 27.5215 |
| `Opacus sigma = 1.30 (Dense)` | 0.9189 | 0.9194 | 0.9191 | 0.9324 | 0.0761 | 0.4467 | 1.9566 | 20.0677 |
| `Opacus sigma = 0.65 + Top-k (5%)` | 0.9189 | 0.9194 | 0.9191 | 0.9366 | 0.0758 | 0.4324 | 9.5303 | 40.3749 |

Two privacy-utility results stand out from Table IV:

1. **10.3x Tighter Accounting via Subsampled Rényi DP:** Increasing $\sigma$ from `0.50` to `1.30` lowers $\varepsilon_{\text{RDP}}$ by $10.0\times$ (from `19.6088` to **1.9566**), yielding a **10.3x tighter** formal privacy guarantee than the unamplified linear bound ($\varepsilon_{\text{lin}} = 20.0677$ at $\sigma = 1.30$). Across this $10\times$ privacy tightening, test accuracy shifts by only 0.0002 (`0.9191` to `0.9189`, confusion matrix `[[2500, 206], [159, 1635]]`), accompanied by a modest loss rise (`0.4090` to `0.4467`).
2. **95% Coordinate Compression Without Utility Loss:** Enabling energy-preserving Top-$k$ sparsification ($\rho = 0.05$) alongside $\sigma = 0.65$ DP-SGD transmits only 5% of dense weight-matrix coordinates while retaining **0.9189** accuracy (`0.9191` F1, `0.9366` ROC-AUC, `0.0758` FPR, confusion matrix `[[2501, 205], [160, 1634]]`) at unchanged $\varepsilon_{\text{RDP}} = 9.5303$.

---

## VI. Discussion, Limitations & Future Directions

### A. Operational Deployment & Multi-Environment Execution

Beyond reproducible single-process evaluation (`src/federated_runner.py`), Qelvari supports two production-oriented execution modes. First, `src/flower_federation.py` and `docker-compose.multinode.yml` orchestrate containerized `InstitutionalSuperNode` processes communicating with `CentralFederatedServer` over Flower (`flwr`) gRPC, enforcing container-level network isolation across `Client 1 - Bank` through `Client 5 - Cloud Provider`. Second, the FastAPI console (`app/main.py`) runs on Vercel Fluid Compute (`https://qelvari.vercel.app`), pairing a Three.js 3D consensus view with live SOC CSV scoring (`predict_flows_from_dataframe()`) backed by persisted `.pt` checkpoints and verifiable `audit_log.json` chains. Consistent with Table IV, combining $\sigma = 0.65$ Opacus DP-SGD with 5% Top-$k$ sparsification preserves detection fidelity (`0.9189` vs. `0.9191` dense accuracy) while pruning 95% of weight-update coordinates over gRPC and serverless links.

### B. Cryptographic & Algorithmic Limitations

Three concrete limitations bound Qelvari v2.5's current security and statistical guarantees:

1. **Single-Coordinator Screening vs. Multi-Server Zero-Knowledge Proofs:** Although `PedersenCommitment` provides RFC 3526 1536-bit discrete-log homomorphic commitment checking (`commit_homomorphic()`, `verify_homomorphic_sum()`) and `SecureAggregationEngine` ensures pairwise mask recovery across surviving silos (`aggregate_masked_surviving()`), `CentralFederatedServer` currently operates as a single coordinator. Because head-aware Byzantine screening (`src/defenses.py`) inspects per-client update geometry to reject poisoned models prior to averaging, verification relies on plaintext post-filter updates rather than distributed zero-knowledge range and cosine-norm proofs as in `RoFL` [4] or dual-server secret sharing as in `ELSA` [5]. Consequently, an honest-but-curious coordinator that bypasses `SecAgg+` isolation could observe unmasked surviving vectors unless trusted execution enclaves or zero-knowledge screening circuits are added.
2. **Conservative `f = 1` Trimming in Benign Rounds:** Under $K = 5$ silos, `Multi-Krum` with $f = 1$ unconditionally discards one client update per round even when all participants are honest (Table II and Table IV). While aggregate binary accuracy remains near 91.9%, permanently discarding natural benign variance can slow minority-class convergence under strongly non-IID institutional traffic.
3. **Residual Targeted Backdoor Attack Success Rate:** While head-aware defenses completely neutralize $-25\times$ `model_scaling` and norm-bounded `adaptive_poisoning`, sparse trigger activations under `backdoor` poisoning (`trigger_value = 4.5`) evade hard DBSCAN outlier rejection (`Flagged Silo = None` in Table III), leaving a residual **0.1076** `ASR` under `FLAME` despite halving the `0.2146` `FedAvg` rate.

### C. Future Directions

Three research directions follow directly from these findings: (i) coupling zero-knowledge $\ell_2$-norm and directional-alignment proofs directly to RFC 3526 Pedersen commitments so Byzantine filtering can execute without plaintext client updates at the coordinator; (ii) replacing static $f = 1$ trimming with calibrated anomaly $p$-values or adaptive reputation weighting (`ClientReputationTracker`) paired with personalized per-silo classification heads under non-IID traffic skew; and (iii) augmenting server aggregation with spectral signature analysis and neuron-activation pruning to eliminate the residual `0.1076` backdoor `ASR`.

---

## VII. Conclusion

Qelvari demonstrates that cross-silo network intrusion detection can preserve raw telemetry sovereignty and adversarial robustness without sacrificing detection fidelity. By unifying zero-leakage sufficient-statistics preprocessing (`FederatedFeatureTransformer`), four Opacus-compatible tabular and unsupervised PyTorch backbones (`MLPIDSModel`, `ResNetIDSModel`, `AttentionIDSModel`, `AutoencoderIDSModel`), tight subsampled Rényi DP accounting ($\varepsilon_{\text{RDP}}$ at $\delta = 10^{-5}$) with 5% energy-preserving Top-$k$ sparsification, RFC 3526 discrete-log Pedersen commitments with drop-resilient `SecAgg+`, and head-aware Byzantine consensus sealed to a SHA-256 hash-chained audit ledger, Qelvari delivers an end-to-end verifiable defense mesh across `Client 1 - Bank` through `Client 5 - Cloud Provider`. Deterministic 3-round evaluations on UNSW-NB15 and CICIDS2017 confirm strong clean utility (up to 0.9191 accuracy and 0.9412 ROC-AUC supervised; 0.9102 accuracy and 0.9405 ROC-AUC unsupervised), 10.3x tighter privacy accounting ($\varepsilon_{\text{RDP}} = 1.9566$ vs. $\varepsilon_{\text{lin}} = 20.0677$ at $\sigma = 1.30$ with 0.9189 accuracy), and decisive resilience against scaling and stealth norm-bounded poisoning attacks that otherwise collapse `FedAvg`, while framing clear cryptographic and backdoor-pruning next steps for federated security infrastructure.

---

## References

[1] B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. A. y Arcas, "Communication-Efficient Learning of Deep Networks from Decentralized Data," in *Proc. International Conference on Artificial Intelligence and Statistics (AISTATS)*, 2017, pp. 1273–1282.

[2] K. Bonawitz et al., "Practical Secure Aggregation for Privacy-Preserving Machine Learning," in *Proc. ACM SIGSAC Conference on Computer and Communications Security (CCS)*, 2017, pp. 1175–1191.

[3] J. H. Bell, K. A. Bonawitz, A. Gascón, T. Lepoint, and M. Raykova, "Secure Single-Server Aggregation with (Poly)Logarithmic Overhead," in *Proc. ACM SIGSAC Conference on Computer and Communications Security (CCS)*, 2020, pp. 1253–1269.

[4] L. Lycklama, L. Burkhalter, A. Viand, N. Küchler, and A. Hithnawi, "RoFL: Robustness of Secure Federated Learning," in *Proc. IEEE Symposium on Security and Privacy (S&P)*, 2023, pp. 453–476.

[5] M. Rathee, C. Shen, S. Wagh, and R. A. Popa, "ELSA: Secure Aggregation for Federated Learning with Malicious Actors," in *Proc. IEEE Symposium on Security and Privacy (S&P)*, 2023, pp. 1961–1979.

[6] T. D. Nguyen et al., "FLAME: Taming Backdoors in Federated Learning," in *Proc. USENIX Security Symposium*, 2022, pp. 1415–1432.

[7] X. Cao, M. Fang, J. Liu, and N. Z. Gong, "FLTrust: Byzantine-Robust Federated Learning via Trust Bootstrapping," in *Proc. Network and Distributed System Security Symposium (NDSS)*, 2021.

[8] P. Blanchard, E. M. El Mhamdi, R. Guerraoui, and J. Stainer, "Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent," in *Proc. Advances in Neural Information Processing Systems (NeurIPS)*, 2017, pp. 119–129.

[9] D. Yin, Y. Chen, R. Kannan, and P. Bartlett, "Byzantine-Robust Distributed Learning: Towards Optimal Statistical Rates," in *Proc. International Conference on Machine Learning (ICML)*, 2018, pp. 5650–5659.

[10] I. Mironov, "Rényi Differential Privacy," in *Proc. IEEE Computer Security Foundations Symposium (CSF)*, 2017, pp. 263–275.

[11] A. Yousefpour et al., "Opacus: User-Friendly Differential Privacy Library in PyTorch," in *Proc. NeurIPS Workshop on Privacy in Machine Learning*, 2021.

[12] L. Zhu, Z. Liu, and S. Han, "Deep Leakage from Gradients," in *Proc. Advances in Neural Information Processing Systems (NeurIPS)*, 2019, pp. 14774–14784.

[13] T. D. Nguyen, S. Marchal, M. Miettinen, H. Fereidooni, N. Asokan, and A.-R. Sadeghi, "DÏoT: A Federated Self-Learning Anomaly Detection System for IoT," in *Proc. IEEE International Conference on Distributed Computing Systems (ICDCS)*, 2019, pp. 756–767.

[14] V. Mothukuri, P. Khare, R. M. Parizi, S. Pouriyeh, A. Dehghantanha, and G. Srivastava, "Federated-Learning-Based Anomaly Detection for IoT Security Attacks," *IEEE Internet of Things Journal*, vol. 9, no. 4, pp. 2545–2554, Feb. 2022.

[15] V. Rey, P. M. Sánchez Sánchez, A. Huertas Celdrán, G. Bovet, and M. Jaggi, "Federated Learning for Malware Detection in IoT Devices," *Computer Networks*, vol. 204, art. no. 108693, Feb. 2022.

[16] G. Singh, K. Sood, P. Rajalakshmi, D. D. N. Nguyen, and Y. Xiang, "Evaluating Federated Learning-Based Intrusion Detection Scheme for Next Generation Networks," *IEEE Transactions on Network and Service Management*, vol. 21, no. 4, pp. 4816–4829, Aug. 2024.

[17] N. Moustafa and J. Slay, "UNSW-NB15: A Comprehensive Data Set for Network Intrusion Detection Systems," in *Proc. IEEE Military Communications and Information Systems Conference (MilCIS)*, 2015, pp. 1–6.

[18] I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization," in *Proc. International Conference on Information Systems Security and Privacy (ICISSP)*, 2018, pp. 108–116.