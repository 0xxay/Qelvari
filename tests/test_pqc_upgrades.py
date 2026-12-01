"""
test_pqc_upgrades.py — Unit & Security Tests for Qelvari Post-Quantum Cryptographic Add-Ons.

Verifies:
1. Ring-LWE (`RLWE-256`) SIMD Homomorphic Encryption & 3072-bit Paillier default hardening.
2. Module-LWE (`ML-KEM-768` architecture) IND-CCA2 key encapsulation + `SecAgg+` mask recovery.
3. Ajtai Short Integer Solution (`SIS`) homomorphic lattice commitments & `SHA3-256` bindings.
4. `ML-DSA` (Fiat-Shamir with Aborts, q=8380417) signatures & signed `audit_log.json` tampering checks.
5. End-to-end PQC federated aggregation & forged-signature silo quarantine, plus hybrid TLS 1.3 helper.
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.client import InstitutionalSuperNode
from src.pqc import (
    AjtaiLatticeCommitment,
    MLDSASignatureEngine,
    MLKEMKeyExchange,
    RLWEHomomorphicEngine,
    configure_hybrid_pqc_tls_context,
)
from src.privacy import (
    HomomorphicEncryptionEngine,
    PedersenCommitment,
    SecureAggregationEngine,
)
from src.server import CentralFederatedServer


class TestPostQuantumUpgrades(unittest.TestCase):

    def test_01_rlwe_lattice_homomorphic_encryption_and_paillier_3072_default(self):
        """Verify 5-silo SIMD RLWE-256 homomorphic encryption and 3072-bit default Paillier key length."""
        default_he = HomomorphicEncryptionEngine()
        self.assertEqual(default_he.key_length, 3072)

        rlwe_he = HomomorphicEncryptionEngine(scheme="rlwe")
        pub, priv = rlwe_he.generate_keys()

        rng = np.random.default_rng(2026)
        silo_vectors = [rng.uniform(-1.5, 1.5, size=(64,)).astype(np.float32) for _ in range(5)]
        expected_sum = sum(silo_vectors)

        ciphertexts = [rlwe_he.encrypt_vector(v, pub) for v in silo_vectors]
        agg_ct = rlwe_he.aggregate_encrypted(ciphertexts)
        decrypted_sum = rlwe_he.decrypt_vector(agg_ct, priv, original_shape=(64,))
        np.testing.assert_allclose(decrypted_sum, expected_sum, atol=1.5e-3)

        # Wrong secret key must NOT recover plaintext sum
        _, wrong_priv = RLWEHomomorphicEngine().generate_keys()
        wrong_dec = rlwe_he.decrypt_vector(agg_ct, wrong_priv, original_shape=(64,))
        self.assertFalse(np.allclose(wrong_dec, expected_sum, atol=0.1))

    def test_02_ml_kem_768_cca2_and_secagg_pairwise_masks(self):
        """Verify ML-KEM-768 encapsulation, CCA2 implicit rejection, and SecAgg+ PQC mask cancellation."""
        pk, sk = MLKEMKeyExchange.keygen()
        ct, ss_enc = MLKEMKeyExchange.encapsulate(pk)
        ss_dec = MLKEMKeyExchange.decapsulate(ct, sk)
        self.assertEqual(len(ss_enc), 32)
        self.assertEqual(ss_enc, ss_dec)

        # Tampering with ciphertext triggers Fujisaki-Okamoto CCA2 implicit rejection
        tampered_ct = {"u": ct["u"].copy(), "v": ((ct["v"].astype(np.int32) + 511) % 3329).astype(np.int16)}
        ss_rejected = MLKEMKeyExchange.decapsulate(tampered_ct, sk)
        self.assertNotEqual(ss_enc, ss_rejected)

        # Verify SecAgg+ with ML-KEM pairwise seeds cancels exactly even when Client 2 is dropped
        secagg = SecureAggregationEngine(num_clients=5, seed=99, pqc_kem_enabled=True)
        client_ids = [0, 1, 2, 3, 4]
        updates = {cid: {"w": torch.full((8, 4), float(cid + 1))} for cid in client_ids}
        weights = {cid: 100.0 for cid in client_ids}

        masks = secagg.generate_pairwise_masks(client_ids, updates[0])
        self.assertTrue(secagg.last_kem_verified)

        masked = {
            cid: secagg.apply_mask({"w": updates[cid]["w"] * weights[cid]}, masks[cid])
            for cid in client_ids
        }
        surviving = [0, 1, 3, 4]
        recovered = secagg.aggregate_masked_surviving(masked, surviving, client_ids, weights)
        expected_mean = sum(float(c + 1) for c in surviving) / len(surviving)
        self.assertTrue(torch.allclose(recovered["w"], torch.full((8, 4), expected_mean), atol=1e-4))

    def test_03_ajtai_sis_lattice_and_sha3_commitments(self):
        """Verify SHA3-256 bindings, Ajtai SIS homomorphic sum, and short-blinding norm enforcement."""
        pc = PedersenCommitment()
        vec = np.array([3.141593], dtype=np.float64)
        digest, bf = pc.commit_sha3(vec)
        self.assertTrue(pc.verify_sha3(vec, digest, bf))
        self.assertFalse(pc.verify_sha3(np.array([3.141594]), digest, bf))

        norms = [0.85, 1.15, 0.95, 1.05, 1.25]
        c_list = []
        r_sum = np.zeros(AjtaiLatticeCommitment.M_COLS, dtype=np.int64)
        for v in norms:
            c_i, r_i = pc.commit_pqc(v)
            c_list.append(c_i)
            r_sum += np.asarray(r_i, dtype=np.int64)

        self.assertTrue(pc.verify_pqc_sum(c_list, sum(norms), r_sum.tolist()))
        self.assertFalse(pc.verify_pqc_sum(c_list, sum(norms) + 0.02, r_sum.tolist()))

        # Excessive blinding norm (> K * BETA) must be rejected to preserve SIS binding
        aj = AjtaiLatticeCommitment()
        huge_r = np.full(aj.M_COLS, aj.BETA * 10, dtype=np.int64)
        c_bad, r_bad = aj.commit_lattice(1.0, blinding_vec=huge_r)
        self.assertFalse(aj.verify_lattice(1.0, c_bad, r_bad, max_participants=1))

    def test_04_ml_dsa_lattice_signatures_and_signed_audit_ledger(self):
        """Verify ML-DSA sign/verify and tamper detection on ML-DSA-signed audit_log.json."""
        pk, sk = MLDSASignatureEngine.keygen()
        payload = b"qelvari-round-1:sha3=deadbeef"
        sig = MLDSASignatureEngine.sign(payload, sk)
        self.assertTrue(MLDSASignatureEngine.verify(payload, sig, pk))
        self.assertFalse(MLDSASignatureEngine.verify(payload + b"x", sig, pk))

        bad_sig = dict(sig)
        bad_sig["c_tilde"] = "00" * 32
        self.assertFalse(MLDSASignatureEngine.verify(payload, bad_sig, pk))

        with tempfile.TemporaryDirectory() as tmpdir:
            audit_path = Path(tmpdir) / "audit_log.json"
            server = CentralFederatedServer(input_dim=16, pqc_enabled=True, enable_audit_log=True)
            server._record_audit_block(1, [0, 1, 2, 3], [4], {"accuracy": 0.91, "f1": 0.91, "loss": 0.31}, pqc_kem_verified=True)
            audit_path.write_text(json.dumps(server.audit_log, indent=2), encoding="utf-8")

            valid, msg = CentralFederatedServer.verify_audit_log(audit_path)
            self.assertTrue(valid)
            self.assertIn("ML-DSA PQC-signed", msg)

            # Corrupt only the ML-DSA signature while leaving SHA-256 block_hash untouched
            chain = json.loads(audit_path.read_text(encoding="utf-8"))
            chain[0]["pqc_signature"]["c_tilde"] = "ff" * 32
            audit_path.write_text(json.dumps(chain, indent=2), encoding="utf-8")

            valid_after, err_msg = CentralFederatedServer.verify_audit_log(audit_path)
            self.assertFalse(valid_after)
            self.assertIn("ML-DSA post-quantum signature tampering", err_msg)

    def test_05_end_to_end_pqc_round_and_forged_signature_quarantine(self):
        """Verify full SuperNode -> CentralFederatedServer PQC + RLWE-256 round and signature quarantine."""
        ctx, tls_policy = configure_hybrid_pqc_tls_context()
        self.assertIsNotNone(ctx)
        self.assertTrue(tls_policy.startswith("TLS1.3-"))

        input_dim = 12
        server = CentralFederatedServer(
            input_dim=input_dim,
            model_type="mlp",
            defense_strategy="multi_krum",
            secagg_enabled=True,
            pqc_enabled=True,
            lattice_he_enabled=True,
            num_clients=5,
            enable_audit_log=False,
        )
        server.test_loader = DataLoader(
            TensorDataset(torch.randn(64, input_dim), torch.randint(0, 2, (64,))), batch_size=32
        )

        global_w = server.get_global_weights()
        updates = {}
        counts = {}
        telemetry_list = []

        for cid in range(5):
            node = InstitutionalSuperNode(
                client_id=cid,
                input_dim=input_dim,
                model_type="mlp",
                dp_enabled=False,
                pqc_enabled=True,
            )
            node.train_loader = DataLoader(
                TensorDataset(torch.randn(48, input_dim), torch.randint(0, 2, (48,))), batch_size=24
            )
            node.num_samples = 48
            upd, tel = node.train_local_round(global_w, epochs=1, lr=0.002)
            updates[cid] = upd
            counts[cid] = 48
            telemetry_list.append(tel)

        secagg = SecureAggregationEngine(num_clients=5, pqc_kem_enabled=True)
        masks = secagg.generate_pairwise_masks(list(updates.keys()), updates[0])
        masked = {
            cid: secagg.apply_mask({k: (v.float() * counts[cid] if v.is_floating_point() else v) for k, v in updates[cid].items()}, masks[cid])
            for cid in updates
        }

        res = server.aggregate_and_evaluate(
            round_num=1,
            client_updates=updates,
            client_sample_counts=counts,
            masked_updates=masked,
            secagg_engine=secagg,
            client_telemetry=telemetry_list,
        )
        self.assertTrue(res["commitments_verified"])
        self.assertTrue(res["pqc_kem_verified"])
        self.assertTrue(res["pqc_lattice_verified"])
        self.assertTrue(res["pqc_signatures_verified"])
        self.assertEqual(res["he_scheme"], "RLWE-256")

        # Forging Client 3's ML-DSA signature must quarantine Client 3 (cid=2)
        telemetry_list[2]["pqc_signature"] = {"alg": "ML-DSA-LATTICE", "c_tilde": "11" * 32, "z": telemetry_list[2]["pqc_signature"]["z"]}
        all_ok, tampered_cids = server.verify_client_commitments(updates, telemetry_list)
        self.assertFalse(all_ok)
        self.assertIn(2, tampered_cids)


if __name__ == "__main__":
    unittest.main()
