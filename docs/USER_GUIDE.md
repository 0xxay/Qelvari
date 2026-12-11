# Qelvari User Guide (`v2.7.0`)

- **Live Web Console:** https://qelvari.vercel.app
- **Downloadable Black & White PDF Guide:** [Qelvari_User_Guide.pdf](../Qelvari_User_Guide.pdf)
- **GitHub Repository:** https://github.com/0xxay/Qelvari

## Executive Overview & Role of the 5 Institutional SuperNodes

**Qelvari** enables five sovereign organizations (**`Client 1 - Bank`**, **`Client 2 - Hospital`**, **`Client 3 - Enterprise`**, **`Client 4 - Government`**, and **`Client 5 - Cloud Provider`**) to collaboratively train PyTorch neural intrusion detectors without sharing raw PCAP, NetFlow, or SIEM telemetry.

- **Separate Institutional Data Partitions:** Each organization retains 100% of its raw network logs locally on its own separate data partition and transmits only Differentially Private, post-quantum masked model updates.
- **Why All 5 Clients Run Together Each Round:** Federated learning requires multiple participating silos in every round so honest institutions can build shared immunity while Byzantine consensus filters screen out poisoned updates. Selecting a **Target Compromised Silo** in the Workbench designates which single institution acts as a breached insider during that 5-silo round.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'background': '#ffffff', 'primaryColor': '#ffffff', 'primaryTextColor': '#000000', 'primaryBorderColor': '#000000', 'lineColor': '#000000', 'secondaryColor': '#ffffff', 'tertiaryColor': '#ffffff', 'fontFamily': 'Segoe UI, sans-serif' }}}%%
flowchart LR
    A["STEP 1: Configure Mesh\nSelect UNSW/CICIDS, model,\nOpacus DP, PQC & defense"] --> B["STEP 2: Train & Screen\nStream live SSE rounds;\nisolate rogue silos & sign ML-DSA"]
    B --> C["STEP 3: Suricata & Scan\nTail live eve.json or upload\n.pcap / .json / .csv captures"]
    C --> D["STEP 4: War-Game & SIEM\nCompare Normal FL vs. Qelvari;\nexport ECS, CEF & STIX 2.1"]
```

---

## 1. Console Navigation, Live Status Indicators, and 5 Workspace Views

### Top-Bar Status Indicators

| Status Indicator | Operational Meaning |
| :--- | :--- |
| **`5/5 Silos`** | All five institutions (`Client 1 - Bank` through `Client 5 - Cloud Provider`) have isolated local data partitions ready. |
| **`SecAgg+ & PQC Verified`** | `ML-KEM-768` pairwise masks concealed individual updates in transit, `Ajtai SIS` / Pedersen bindings matched, and `ML-DSA` signatures verified. |
| **`Opacus Tight RDP (ε)`** | Cumulative Rényi Differential Privacy budget (`ε` at `δ = 1e-5`). Lower `ε` indicates stronger formal resistance against single-flow reconstruction. |
| **`SHA-256 + ML-DSA Intact`** | Every round is hash-chained and lattice-signed in `audit_log.json`, making historical metrics and quarantined silos tamper-evident. |

### The 5 Console Views

| Workspace View | Capabilities & Controls |
| :--- | :--- |
| **1. `Overview`** | Interactive 3D WebGL consensus stage (with **Pause 3D** and **Obsidian Dark / Daylight** theme switcher), 4-column **Federation Simulation Workbench** with live Server-Sent Events (SSE) round streaming, 6 KPI tiles, 5 Institutional SuperNode cards, convergence charts, and held-out confusion matrix. |
| **2. `Flow Scanner`** | **Live Suricata NIDS & SIEM Co-Processor** (`eve.json` incremental tailing, `Auto-Stream (2s)`, closed-loop `sid:9400001+` dynamic rule synthesis & `suricatasc` hot-reload, **ECS 8.11 JSONL**, **CEF Syslog**, and **STIX 2.1** exports) plus `.pcap`/`.pcapng`, Suricata/Zeek `.json`/`.jsonl`, and `.csv` upload with `Gradient × Input` XAI and PSI Concept Drift alerts. |
| **3. `Defense Lab`** | **Multi-Stage Red-Team War-Game** (`Normal FedAvg` vs. `Qelvari + Suricata` side-by-side), Byzantine quarantine verdict banner, `ML-DSA` + `SHA-256` hash-chain verifier, and empirical defense benchmark matrix. |
| **4. `Cryptography`** | 5-stage zero-leakage signal path (`Local Silo SGD` → `Opacus DP-SGD` → `ML-KEM-768 SecAgg+ & Ajtai SIS` → `Byzantine Screen` → `Global .pt`), `RLWE-256` Lattice HE, and `UNSW-NB15` (10-class) / `CICIDS2017` (15-class) attack schemas. |
| **5. `Architecture`** | Production SOC placement matrix comparing Qelvari `v2.7` against centralized Cloud SIEM lakes, static STIX/TAXII feeds, and vanilla `FedAvg`. |

> [!NOTE]
> **Session Isolation & Cold-Start Timing:** Every browser session runs in its own isolated sandbox (`session_id`) so concurrent visitors never overwrite one another's models or audit ledgers. After 5 minutes of cloud inactivity, the first action takes 5 to 10 seconds while PyTorch initializes; subsequent runs stream in 2 to 5 seconds.

---

## 2. Configuring the Federation Simulation Workbench

Open the **Federation Simulation Workbench** on `Overview` (or click **Run Mesh** in the top bar), adjust parameters across the four columns, and click **`Run Federation Experiment`**.

### Column 1: Dataset & Neural Backbone
- **Benchmark Schema:** Choose `UNSW-NB15` (42 raw flow features, 10 classes) or `CICIDS2017` (78 official CICFlowMeter features, 15 classes), standardized without data leakage via additive silo sufficient statistics.
- **Model Architecture:**
  - `1D ResNet (Residual)`: Highest all-around tabular detection accuracy.
  - `Deep MLP (Tabular)`: Fast multi-layer baseline.
  - `8-Token Feature Attention`: Self-attention across grouped flow token representations.
  - `Zero-Day Autoencoder (MSE)`: Trains exclusively on benign traffic to detect novel attacks via reconstruction error.
- **Federated Rounds (`2–5`), Multi-Class, Non-IID & FedPer:** Enable **Multi-Class Attribution** for exact attack family labels, **Non-IID Skew (Dirichlet α=0.5)** for heterogeneous sector distributions, and **Personalized Silo Heads (FedPer)** to keep local classifier heads specialized per institution.

### Column 2: Privacy & Post-Quantum Cryptography
- **Opacus Per-Sample DP-SGD:** Clips per-sample gradient norms (`Clipping Norm C`) on an isolated model copy and injects calibrated Gaussian noise (`σ`), accounted via Poisson-subsampled Rényi DP.
- **Drop-Resilient SecAgg+:** Conceals individual client updates from the aggregator and deterministically cancels pairwise masks even if a malicious client is dropped mid-round.
- **Post-Quantum Suite (`ML-KEM · ML-DSA · SIS`):** Replaces classical key exchange and signatures with Module-LWE `ML-KEM-768` (IND-CCA2 + `SHAKE-256`), `SHA3-256` + Ajtai `SIS` short-integer lattice commitments, and `ML-DSA` lattice signatures.
- **RLWE-256 Lattice HE / Paillier HE:** Homomorphically encrypts output-head weights (`RLWE-256` 5-silo SIMD lattice encryption or `3072-bit` Paillier HE).
- **Energy-Conserving Top-k (`5%`) & Local DP:** Transmits only the top 5% largest weight updates (mitigating Deep Leakage from Gradients) and optionally applies Warner Randomized Response label privacy.

### Column 3: Adversarial Red-Team
- **None (All 5 Silos Honest):** Cooperative training across all five institutions.
- **Model Poisoning (Scaling -25x):** Multiplies the compromised client's weight update by `-25` to wreck unprotected global convergence.
- **Stealth Adaptive Norm Poisoning:** Inverts update direction while matching honest L2 norms to evade naive magnitude thresholds.
- **Data Poisoning (Label Flip):** Trains the compromised client on inverted labels marking real attacks as `"Benign"`.
- **Targeted Backdoor Trigger:** Stamps a covert feature trigger onto attack flows and tracks **Backdoor Attack Success Rate (ASR)**.
- **Target Compromised Silo & Counterfactual Backdoor Fine-Pruning:** Choose `Client 1 - Bank` through `Client 5 - Cloud Provider` as the adversary, and toggle **Counterfactual Backdoor Fine-Pruning** to prune dormant Trojan channels after aggregation.

### Column 4: Byzantine Consensus & Execute
- **Adaptive Multi-Krum (Geometric + MAD Gate):** Retains the tightest geometric cluster using a Median Absolute Deviation gate (`0` honest false drops when all silos are clean; automatic outlier and collusion isolation under attack).
- **Zero-Knowledge Blinded SecAgg+ (Lattice ZKP):** Verifies masked lattice norm proofs and aggregates masked updates directly so the server never inspects unmasked individual client updates.
- **FLAME & FLAME + Backdoor Fine-Pruning:** Angular clustering, adaptive norm clipping, and post-aggregation dormant-channel pruning.
- **Norm + Head Sign Guard, Cosine Similarity (FLTrust), Client Reputation EMA, Adaptive Clip Norm, Coordinate-Wise Median, Trimmed Mean, and FedAvg (Unprotected Baseline).**

---

## 3. Real-Time Suricata NIDS Bridge, SOC Integration, and Flow Scanning

### Where Qelvari Sits in a Running Enterprise SOC
Qelvari operates as an **AI Threat-Scoring & Federated Learning Co-Processor** connected to your existing NIDS, SIEM, and SOAR—not as a replacement log-storage SIEM:

1. **Inside Each Organization's SOC Perimeter (On-Prem or VPC):** The local SuperNode ingests normalized flow features from SIEM logs, Zeek, or Suricata `eve.json`. Local SGD, Opacus DP-SGD, and `ML-KEM-768 SecAgg+` run strictly on-site before outbound transmission.
2. **Consortium / ISAC Coordinator Hub:** Screens masked updates via Byzantine / Lattice ZKP defenses, aggregates clean weights, and publishes the `ML-DSA` signed `.pt` global checkpoint.
3. **Closed-Loop Suricata & Multi-SIEM Enforcement:** Locally, `SuricataBridgeEngine` tails `/var/log/suricata/eve.json` in `240`-flow burst windows, scores traffic with the federated `.pt` detector, writes deduplicated dynamic rules (`sid:9400001+`) into `qelvari_dynamic.rules` for high-confidence (`>= 0.85`) intrusions, triggers zero-downtime `suricatasc -c reload-rules` (or `SIGUSR2`), and exports enriched detections to SIEM/SOAR platforms in **Elastic ECS 8.11 (`.jsonl`)**, **ArcSight/QRadar/Sentinel CEF:0 (file + UDP RFC-5424 Syslog)**, and **OASIS STIX 2.1 (`.json`)**.

### Using the `Flow Scanner` View
- **Live Suricata Co-Processor Bar:** Click **`Poll Live eve.json`** or toggle **`Auto-Stream (2s)`** to score live Suricata EVE telemetry, monitor `EVE Flows Tailed`, `AI Intrusions`, `Dynamic Rules (sid:9400001+)`, and `Hot Reloads`, and download **`ECS JSONL`**, **`CEF Syslog`**, or **`STIX 2.1`** threat bundles.
- **Multi-Format Capture Upload (`.pcap`, `.json`, `.jsonl`, `.csv`):** Click **`Download Sample .pcap`** or upload any Wireshark packet capture (`.pcap`/`.pcapng`), Suricata `eve.json` / Zeek `conn.log` (`.json`/`.jsonl`), or UNSW-NB15 / CICIDS2017 `.csv` up to `4.2 MB`, then click **`Scan Network Flows`**.
- **Per-Flow XAI, 5-Tuple, Concept Drift & Firewall Rules:** Inspect `Endpoint_5Tuple` (`Src_IP:Port -> Dst_IP:Port [Proto]`), `BENIGN`/`INTRUSION` verdicts, visual `Threat Confidence`, `Gradient × Input` **Primary Anomaly Signal**, Population Stability Index (**PSI Concept Drift**) retraining alerts, and auto-generated **Suricata IDS & `iptables` mitigation rules** (`Copy Ruleset` / `Export SOC Report (CSV)`).

---

## 4. Five Practical Workflows & Live Sensor Quickstart

1. **Measure Undefended Poisoning Impact:** In the Workbench, set **Attack Vector** to `Model Poisoning (Scaling -25x)` and **Aggregation Defense** to `FedAvg (Unprotected Baseline)`, then click **`Run Federation Experiment`**. Global accuracy drops from ~`92–95%` to ~`40%`.
2. **Isolate a Compromised Silo Automatically:** Keep `Model Poisoning` (or `Stealth Adaptive Norm Poisoning`) on `Client 3 - Enterprise`, switch **Aggregation Defense** to `Adaptive Multi-Krum` or `Zero-Knowledge Blinded SecAgg+`, and click **`Run Federation Experiment`**. Open **`Defense Lab`** to verify `Client 3 - Enterprise` is quarantined while global accuracy holds above `92%`.
3. **Run the Multi-Stage Red-Team War-Game (`Normal FL` vs. `Qelvari + Suricata`):** Open **`Defense Lab`**, pick an attack vector and compromised institution in **Multi-Stage Red-Team War-Game**, and click **`Run Comparative War-Game`**. Compare side-by-side how unprotected `FedAvg` leaks `Client 1 - Bank` features (`cos = 1.0000`) and misses `10/10` zero-signature covert port-`443` C2 flows, whereas `Qelvari + Suricata` blocks gradient inversion, isolates the rogue silo, catches `10/10` covert C2 flows, and hot-reloads `sid:9400001+` Suricata rules.
4. **Scan a Raw Wireshark `.pcap` & Export SIEM Bundles:** Open **`Flow Scanner`**, click **`Download Sample .pcap`**, upload `qelvari_sample_capture.pcap`, and click **`Scan Network Flows`**. Filter by **`Intrusions Only`**, copy the generated Suricata/`iptables` ruleset, and export **`Export SOC Report (CSV)`** or **`ECS JSONL` / `CEF Syslog` / `STIX 2.1`**.
5. **Attach a Live Linux / WSL2 or Docker Suricata Sensor:**
   ```bash
   # Native Linux or WSL2 Ubuntu-24.04 AF-PACKET live sensor + Qelvari bridge
   bash deploy/suricata/install_wsl_suricata.sh
   sudo bash deploy/suricata/start_live_sensor.sh eth0

   # Or Docker Compose sidecar stack (Suricata + Qelvari FastAPI bridge)
   docker compose -f docker-compose.suricata.yml up --build
   ```
