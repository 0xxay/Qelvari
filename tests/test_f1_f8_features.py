"""
test_f1_f8_features.py — End-to-End Verification for Limitations L1-L8 & Extra Features F1-F8.

Covers:
- F1 / L7 : Raw Wireshark `.pcap` & Suricata/Zeek JSONL ingestion + `/api/sample-pcap`.
- F2 / F8 : `Gradient x Input` Explainable AI, Suricata/`iptables` rules, & PSI Concept-Drift detection.
- F3 / L1 / L4 : Dataset-matched checkpoint resolution (`UNSW` vs `CICIDS`) & high-accuracy Multi-Class (`>85%`).
- F4 / F5 / L5 / L6 : Adaptive `Multi-Krum` MAD gate (0 honest drops + f=2 collusion rejection),
                      `FedPer` personalized silo heads, and Counterfactual Backdoor Fine-Pruning.
- F7 / L2 : Zero-Knowledge Blinded `SecAgg+` (`SchnorrLatticeZKP` without server reading `client_updates`).
- F6 / L3 / L8 : Live SSE round streaming (`/api/run-stream`), per-session state sandboxing, & HTTP 429 rate limiting.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from fastapi.testclient import TestClient
from torch.utils.data import DataLoader, TensorDataset

from app.main import _RATE_BUCKETS, app
from src.attacks import AdversarialAttacks
from src.client import InstitutionalSuperNode
from src.data_preprocessor import preprocess_dataset
from src.defenses import ByzantineDefenses
from src.federated_runner import run_federated_experiment
from src.models import MLPIDSModel, ResNetIDSModel, resolve_dataset_checkpoint, save_model_checkpoint
from src.pqc import SchnorrLatticeZKP
from src.privacy import SecureAggregationEngine
from src.server import CentralFederatedServer
from src.soc_engine import (
    build_sample_pcap_bytes,
    compute_concept_drift,
    ingest_flow_upload,
)


class TestF1ToF8Upgrades(unittest.TestCase):

    def test_01_f1_l7_pcap_and_zeek_suricata_json_ingestion(self):
        """Verify raw .pcap and Suricata/Zeek JSONL ingestion plus /api/sample-pcap & /api/scan."""
        client = TestClient(app)
        r_pcap = client.get("/api/sample-pcap")
        self.assertEqual(r_pcap.status_code, 200)
        pcap_bytes = r_pcap.content
        self.assertGreater(len(pcap_bytes), 10_000)

        df_unsw, fmt_u = ingest_flow_upload(pcap_bytes, "capture.pcap", dataset_name="unsw")
        df_cic, fmt_c = ingest_flow_upload(pcap_bytes, "capture.pcap", dataset_name="cicids")
        self.assertEqual(fmt_u, "PCAP")
        self.assertEqual(fmt_c, "PCAP")
        self.assertEqual(len(df_unsw), 25)
        self.assertIn("spkts", df_unsw.columns)
        self.assertIn("Destination Port", df_cic.columns)

        zeek_jsonl = (
            b'{"id.orig_h":"10.1.1.5","id.resp_h":"172.16.0.9","id.orig_p":52110,"id.resp_p":443,"proto":"tcp","duration":0.8,"orig_pkts":14,"resp_pkts":12}\n'
            b'{"src_ip":"198.51.100.8","dest_ip":"172.16.0.9","src_port":44001,"dest_port":80,"proto":"tcp","flow":{"age":0.05,"pkts_toserver":450,"pkts_toclient":0,"bytes_toserver":360000,"bytes_toclient":0},"sttl":254}\n'
        )
        df_zeek, fmt_z = ingest_flow_upload(zeek_jsonl, "eve.jsonl", dataset_name="unsw")
        self.assertEqual(fmt_z, "ZEEK_SURICATA_JSON")
        self.assertEqual(len(df_zeek), 2)

        # Upload binary .pcap directly to /api/scan
        res = client.post(
            "/api/scan",
            data={"dataset_name": "unsw", "session_id": "qel-pcaptest"},
            files={"file": ("sample.pcap", pcap_bytes, "application/vnd.tcpdump.pcap")},
        )
        self.assertEqual(res.status_code, 200, res.text)
        payload = res.json()
        self.assertEqual(payload["summary"]["source_format"], "PCAP")
        self.assertEqual(payload["summary"]["total_scanned"], 25)
        self.assertGreater(payload["summary"]["intrusions_flagged"], 0)

    def test_02_f2_f8_xai_mitigation_rules_and_concept_drift(self):
        """Verify XAI Gradient x Input attributions, Suricata/iptables rules, and PSI drift alerts."""
        client = TestClient(app)
        pcap_bytes = build_sample_pcap_bytes()
        res = client.post(
            "/api/scan",
            data={"dataset_name": "unsw", "session_id": "qel-pcaptest"},
            files={"file": ("sample.pcap", pcap_bytes, "application/vnd.tcpdump.pcap")},
        )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        first_row = body["rows"][0]
        self.assertIn("XAI_Top_Attribution", first_row)
        self.assertIn("Mitigation_Action", first_row)
        self.assertGreater(len(body["mitigation_rules"]), 0)
        self.assertIn("sid:9400001", body["mitigation_rules"][0])
        self.assertIn("iptables", body["mitigation_rules"][0])

        rng = np.random.default_rng(7)
        stable = compute_concept_drift(rng.normal(0.0, 1.0, size=(300, 39)), np.full(300, 0.1))
        shifted = compute_concept_drift(rng.normal(3.2, 2.1, size=(300, 39)), np.full(300, 0.5))
        self.assertEqual(stable["status"], "STABLE")
        self.assertFalse(stable["retrain_recommended"])
        self.assertEqual(shifted["status"], "CRITICAL_DRIFT")
        self.assertTrue(shifted["retrain_recommended"])

    def test_03_f3_l1_l4_dataset_matched_checkpoints_and_high_accuracy_multiclass(self):
        """Verify L1 dataset-matched checkpoint resolution and F3/L4 >85% Multi-Class attribution."""
        dim_u, _ = preprocess_dataset("unsw")
        dim_c, _ = preprocess_dataset("cicids")

        with tempfile.TemporaryDirectory() as tmpdir:
            cdir = Path(tmpdir)
            save_model_checkpoint(ResNetIDSModel(input_dim=dim_u, num_classes=2), "unsw", "resnet", dim_u, checkpoint_dir=cdir)
            # Saving CICIDS second overwrites `latest_global.pt` with CICIDS (`dim_c = 78`)
            save_model_checkpoint(ResNetIDSModel(input_dim=dim_c, num_classes=2), "cicids", "resnet", dim_c, checkpoint_dir=cdir)

            resolved_u = resolve_dataset_checkpoint("unsw", checkpoint_dir=cdir)
            resolved_c = resolve_dataset_checkpoint("cicids", checkpoint_dir=cdir)
            self.assertIsNotNone(resolved_u)
            self.assertIsNotNone(resolved_c)
            self.assertIn("unsw", resolved_u.name)
            self.assertIn("cicids", resolved_c.name)

            # High-accuracy 10-class Multi-Class Attribution under Opacus DP (`F3` / `L4`)
            df_mc = run_federated_experiment(
                dataset_name="unsw",
                model_type="resnet",
                multiclass=True,
                num_rounds=3,
                local_epochs=2,
                dp_enabled=True,
                noise_multiplier=0.65,
                defense_strategy="multi_krum",
                enable_audit_log=False,
                results_dir=Path(tmpdir) / "mc_res",
            )
            final_acc = float(df_mc.iloc[-1]["accuracy"])
            self.assertGreaterEqual(final_acc, 0.85, f"Expected >=85% 10-class accuracy, got {final_acc:.4f}")

    def test_04_f4_f5_l5_l6_adaptive_krum_fedper_and_backdoor_fine_pruning(self):
        """Verify Adaptive Multi-Krum (0 honest drops + f=2 collusion drop), FedPer, and Backdoor Pruning."""
        # L5: All 5 silos tightly aligned -> all 5 selected (zero honest institutions dropped!)
        rng_g = torch.Generator().manual_seed(11)
        base_w = torch.randn(16, 8, generator=rng_g) * 0.2
        base_h = torch.tensor([[0.4, -0.4], [-0.3, 0.3]])
        honest_5 = {
            cid: {
                "w": base_w + torch.randn(16, 8, generator=rng_g) * 0.004,
                "h": base_h + torch.randn(2, 2, generator=rng_g) * 0.004,
            }
            for cid in range(5)
        }
        _, selected_clean, _ = ByzantineDefenses.multi_krum(honest_5, f=1, adaptive_gate=True)
        self.assertEqual(len(selected_clean), 5)

        # L6: Two colluding Byzantine silos (`f = 2`, cids 3 and 4) -> both rejected!
        colluding = dict(honest_5)
        colluding[3] = AdversarialAttacks.apply_model_poisoning(honest_5[3], scale_factor=-12.0)
        colluding[4] = AdversarialAttacks.apply_model_poisoning(honest_5[4], scale_factor=-12.0)
        _, selected_collude, _ = ByzantineDefenses.multi_krum(colluding, f=1, adaptive_gate=True)
        self.assertNotIn(3, selected_collude)
        self.assertNotIn(4, selected_collude)

        # F4: Personalized Silo Heads (`FedPer`)
        node = InstitutionalSuperNode(client_id=0, input_dim=10, model_type="mlp", dp_enabled=False, fedper_enabled=True)
        ds = TensorDataset(torch.randn(48, 10), torch.randint(0, 2, (48,)))
        node.train_loader = DataLoader(ds, batch_size=24)
        node.num_samples = 48
        gw = node.model.get_weights()
        node.train_local_round(gw, epochs=1, lr=0.005)
        self.assertGreater(len(node._personal_head_state), 0)
        pers_acc = node.evaluate_personalized(node.train_loader)
        self.assertTrue(0.0 <= pers_acc <= 1.0)

        # F5: Counterfactual Backdoor Fine-Pruning (`prune_backdoor_neurons`)
        model = MLPIDSModel(input_dim=10, num_classes=2)
        with torch.no_grad():
            for mod in model.modules():
                if isinstance(mod, torch.nn.Linear):
                    mod.weight.zero_()
                    if mod.bias is not None:
                        mod.bias.zero_()
            # Normal attacks score class 1 via feature 5; backdoor trigger on col 0 forces class 0 (Benign)
            model.network[0].weight[0, 5] = 2.0
            model.network[0].weight[1, 0] = 6.0
            model.network[4].weight[0, 0] = 2.0
            model.network[4].weight[1, 1] = 6.0
            model.network[8].weight[0, 0] = 2.0
            model.network[8].weight[1, 1] = 6.0
            model.network[11].weight[1, 0] = 3.0   # Attack neuron
            model.network[11].weight[0, 1] = 8.0   # Backdoor -> Benign neuron!

        x_val = torch.zeros(40, 10)
        x_val[20:, 5] = 2.0
        y_val = torch.cat([torch.zeros(20, dtype=torch.long), torch.ones(20, dtype=torch.long)])
        val_loader = DataLoader(TensorDataset(x_val, y_val), batch_size=40)

        asr_before = AdversarialAttacks.evaluate_backdoor_asr(model, val_loader, torch.device("cpu"))
        self.assertGreater(asr_before, 0.80)
        pruned = ByzantineDefenses.prune_backdoor_neurons(model, val_loader, torch.device("cpu"))
        self.assertGreaterEqual(pruned, 1)
        asr_after = AdversarialAttacks.evaluate_backdoor_asr(model, val_loader, torch.device("cpu"))
        self.assertLess(asr_after, 0.05)

    def test_05_f7_l2_zero_knowledge_blinded_secagg_mode(self):
        """Verify server aggregates masked updates & quarantines scaling attack WITHOUT reading client_updates."""
        server = CentralFederatedServer(
            input_dim=10,
            model_type="mlp",
            defense_strategy="zkp_secagg",
            secagg_enabled=True,
            pqc_enabled=True,
            zkp_norm_bound=15.0,
            enable_audit_log=False,
        )
        server.test_loader = DataLoader(TensorDataset(torch.randn(48, 10), torch.randint(0, 2, (48,))), batch_size=24)

        secagg = SecureAggregationEngine(num_clients=5, pqc_kem_enabled=True)
        gw = server.get_global_weights()
        real_updates = {}
        counts = {}
        telemetry_list = []

        for cid in range(5):
            if cid == 2:
                upd = {k: (torch.ones_like(v) * -8.0 if v.is_floating_point() else v) for k, v in gw.items()}
            else:
                upd = {k: (torch.ones_like(v) * 0.02 * (cid + 1) if v.is_floating_point() else v) for k, v in gw.items()}
            norm_val = float(np.sqrt(sum(torch.sum(t ** 2).item() for t in upd.values() if t.is_floating_point())))
            real_updates[cid] = upd
            counts[cid] = 50
            telemetry_list.append({
                "client_id": cid,
                "epsilon": 1.0,
                "rdp_epsilon": 1.0,
                "zkp_norm_proof": SchnorrLatticeZKP.prove_norm_bound(norm_val, 15.0),
            })

        masks = secagg.generate_pairwise_masks(list(real_updates.keys()), real_updates[0])
        masked = {
            cid: secagg.apply_mask(
                {k: (v.float() * counts[cid] if v.is_floating_point() else v) for k, v in real_updates[cid].items()},
                masks[cid],
            )
            for cid in real_updates
        }

        # Pass EMPTY dicts for `client_updates` — proving server NEVER inspects plaintext weights!
        blinded_placeholders = {cid: {} for cid in real_updates}
        res = server.aggregate_and_evaluate(
            round_num=1,
            client_updates=blinded_placeholders,
            client_sample_counts=counts,
            masked_updates=masked,
            secagg_engine=secagg,
            client_telemetry=telemetry_list,
        )
        self.assertIn(2, res["flagged_clients"])
        self.assertNotIn(2, res["accepted_clients"])
        self.assertTrue(res["secagg_verified"])
        self.assertTrue(res["zkp_verified"])

    def test_06_f6_l3_l8_sse_streaming_session_isolation_and_rate_limiting(self):
        """Verify live /api/run-stream SSE events, per-session state sandboxing, and HTTP 429 rate limiting."""
        client = TestClient(app)

        # F6 + L3: Run 2-round SSE stream inside isolated session `qel-alice99`
        with client.stream(
            "POST",
            "/api/run-stream",
            headers={"X-Qelvari-Session": "qel-alice99"},
            json={
                "dataset_name": "unsw",
                "model_type": "mlp",
                "num_rounds": 2,
                "dp_enabled": False,
                "secagg_enabled": True,
                "pqc_enabled": True,
                "defense_strategy": "multi_krum",
                "session_id": "qel-alice99",
            },
        ) as resp:
            self.assertEqual(resp.status_code, 200)
            raw_sse = "".join(resp.iter_text())

        self.assertIn("event: round", raw_sse)
        self.assertIn("event: complete", raw_sse)

        s_alice = client.get("/api/state?dataset=unsw", headers={"X-Qelvari-Session": "qel-alice99"}).json()
        s_bob = client.get("/api/state?dataset=unsw", headers={"X-Qelvari-Session": "qel-bob8888"}).json()
        self.assertEqual(s_alice["session_id"], "qel-alice99")
        self.assertEqual(s_bob["session_id"], "qel-bob8888")
        self.assertEqual(len(s_alice["history"]), 2)
        self.assertNotEqual(s_alice["latest"]["model_type"], s_bob["latest"]["model_type"])

        # L8: Sliding-window rate limiter enforces HTTP 429 when exceeded
        old_rpm = os.environ.get("QELVARI_RATE_LIMIT_RPM")
        os.environ["QELVARI_RATE_LIMIT_RPM"] = "1"
        _RATE_BUCKETS.clear()
        try:
            r1 = client.post(
                "/api/run",
                headers={"X-Enforce-Rate-Limit": "1", "X-Qelvari-Session": "qel-ratetest"},
                json={"dataset_name": "unsw", "model_type": "mlp", "num_rounds": 2, "dp_enabled": False},
            )
            self.assertEqual(r1.status_code, 200)
            r2 = client.post(
                "/api/run",
                headers={"X-Enforce-Rate-Limit": "1", "X-Qelvari-Session": "qel-ratetest"},
                json={"dataset_name": "unsw", "model_type": "mlp", "num_rounds": 2, "dp_enabled": False},
            )
            self.assertEqual(r2.status_code, 429)
            self.assertIn("Retry-After", r2.headers)
        finally:
            _RATE_BUCKETS.clear()
            if old_rpm is None:
                os.environ.pop("QELVARI_RATE_LIMIT_RPM", None)
            else:
                os.environ["QELVARI_RATE_LIMIT_RPM"] = old_rpm


if __name__ == "__main__":
    unittest.main()
