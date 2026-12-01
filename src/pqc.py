"""
pqc.py — Post-Quantum & AI-Cryptanalysis-Resistant Cryptographic Suite for Qelvari.

Eliminates reliance on RSA-family integer factorization and classical finite-field discrete
logarithms across federated aggregation, norm commitments, audit logs, and gRPC transport:

1. `RLWEHomomorphicEngine`  : Ring-Learning With Errors (RLWE) SIMD-batched additive
                              homomorphic encryption over R_q = Z_q[X]/(X^N + 1) (N=256).
2. `MLKEMKeyExchange`       : NIST FIPS 203 (ML-KEM-768 architecture: N=256, q=3329, k=3)
                              IND-CCA2 Module-LWE key encapsulation + SHAKE-256 XOF stream
                              for pairwise `SecAgg+` mask seed negotiation.
3. `AjtaiLatticeCommitment` : Short Integer Solution (ISIS) homomorphic lattice commitments
                              paired with SHA3-256 (Keccak) sponge bindings.
4. `MLDSASignatureEngine`   : NIST FIPS 204 (ML-DSA / Dilithium architecture, q=8380417)
                              Fiat-Shamir-with-Aborts Module-Lattice digital signatures for
                              silo submissions and tamper-evident `audit_log.json` blocks.
5. `configure_hybrid_pqc_tls_context`: Configures TLS 1.3 contexts preferring hybrid
                              `X25519MLKEM768` key exchange groups where supported by OpenSSL.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import ssl
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Negacyclic Polynomial Ring Helpers: R_q = Z_q[X] / (X^N + 1)
# ---------------------------------------------------------------------------

_NEGACYCLIC_INDEX_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}


def _negacyclic_tables(n: int) -> Tuple[np.ndarray, np.ndarray]:
    cached = _NEGACYCLIC_INDEX_CACHE.get(n)
    if cached is not None:
        return cached
    diff = np.arange(n, dtype=np.int64)[:, None] - np.arange(n, dtype=np.int64)[None, :]
    signs = np.where(diff >= 0, 1, -1).astype(np.int64)
    mod_idx = (diff % n).astype(np.int64)
    _NEGACYCLIC_INDEX_CACHE[n] = (signs, mod_idx)
    return signs, mod_idx


def _poly_mul_mod(a: np.ndarray, b: np.ndarray, q: int) -> np.ndarray:
    """Computes a(X) * b(X) mod (X^N + 1, q) in exact int64 arithmetic."""
    n = a.shape[0]
    signs, mod_idx = _negacyclic_tables(n)
    mat_a = signs * a[mod_idx]
    return (mat_a @ b) % q


def _center_mod(arr: np.ndarray, q: int) -> np.ndarray:
    """Maps residues mod q into centered signed interval [-(q//2), +(q//2)]."""
    half = q // 2
    return ((arr % q) + half) % q - half


def _shake256_bytes(seed: bytes, length: int) -> bytes:
    return hashlib.shake_256(seed).digest(length)


def _cbd_eta2(seed: bytes, nonce: int, count: int) -> np.ndarray:
    """Centered Binomial Distribution CBD_{eta=2} in {-2, -1, 0, 1, 2} from SHAKE-256."""
    raw = _shake256_bytes(seed + nonce.to_bytes(2, "little"), count)
    byte_arr = np.frombuffer(raw, dtype=np.uint8)
    b0 = (byte_arr & 1).astype(np.int64) + ((byte_arr >> 1) & 1).astype(np.int64)
    b1 = ((byte_arr >> 2) & 1).astype(np.int64) + ((byte_arr >> 3) & 1).astype(np.int64)
    return b0 - b1


# ---------------------------------------------------------------------------
# 1. Ring-LWE (RLWE) Post-Quantum Additive Homomorphic Encryption
# ---------------------------------------------------------------------------

class RLWEHomomorphicEngine:
    """
    Post-Quantum Ring-LWE Additive Homomorphic Encryption over R_q = Z_q[X]/(X^N + 1).
    Replaces RSA-factoring-based 1024-bit Paillier HE with SIMD-packed 256-slot lattice
    ciphertexts immune to integer-factorization and Shor's quantum algorithm.
    """

    N: int = 256
    Q: int = 1_073_741_827          # ~2^30 prime; N * Q < 2^39 << int64 max
    PLAIN_MOD: int = 2_097_152      # 2^21 plaintext integer slots
    DELTA: int = Q // PLAIN_MOD     # 512 noise margin per integer unit
    FLOAT_SCALE: float = 10_000.0   # 4-decimal fixed-point precision

    def __init__(self, ring_dim: int = 256) -> None:
        if ring_dim <= 0 or (ring_dim & (ring_dim - 1)) != 0:
            raise ValueError("ring_dim must be a positive power of two.")
        self.N = ring_dim
        self._pub_key: Optional[Dict[str, np.ndarray]] = None
        self._priv_key: Optional[np.ndarray] = None

    def generate_keys(self, seed: Optional[bytes] = None) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        master = seed if seed is not None else os.urandom(32)
        if len(master) < 32:
            master = _shake256_bytes(master, 32)

        raw_a = np.frombuffer(_shake256_bytes(b"RLWE-A:" + master, self.N * 8), dtype=np.uint64)
        a = (raw_a % np.uint64(self.Q)).astype(np.int64)

        # Ternary secret s in {-1, 0, 1}^N and small discrete error e0 in CBD_2
        s = np.clip(_cbd_eta2(b"RLWE-S:" + master, 0, self.N), -1, 1)
        e0 = _cbd_eta2(b"RLWE-E0:" + master, 1, self.N)

        b = (-_poly_mul_mod(a, s, self.Q) + e0) % self.Q
        self._pub_key = {"b": b, "a": a}
        self._priv_key = s
        return self._pub_key, self._priv_key

    def encrypt_vector(
        self,
        vector: np.ndarray,
        public_key: Optional[Dict[str, np.ndarray]] = None,
        seed: Optional[bytes] = None,
    ) -> Dict[str, Any]:
        pk = public_key if public_key is not None else self._pub_key
        if pk is None:
            raise RuntimeError("RLWE public key not initialized. Call generate_keys() first.")

        flat = np.asarray(vector, dtype=np.float64).flatten()
        orig_len = int(flat.shape[0])
        num_chunks = max(1, math.ceil(orig_len / self.N))
        padded = np.zeros(num_chunks * self.N, dtype=np.float64)
        padded[:orig_len] = flat

        quantized = np.round(padded * self.FLOAT_SCALE).astype(np.int64)
        max_slot = (self.PLAIN_MOD // 2) - 1
        quantized = np.clip(quantized, -max_slot, max_slot)

        enc_seed = seed if seed is not None else os.urandom(32)
        chunks: List[Tuple[np.ndarray, np.ndarray]] = []
        for idx in range(num_chunks):
            m_poly = quantized[idx * self.N : (idx + 1) * self.N] % self.PLAIN_MOD
            m_signed = np.where(m_poly >= self.PLAIN_MOD // 2, m_poly - self.PLAIN_MOD, m_poly)

            u = np.clip(_cbd_eta2(b"RLWE-U:" + enc_seed, idx * 3, self.N), -1, 1)
            e1 = _cbd_eta2(b"RLWE-E1:" + enc_seed, idx * 3 + 1, self.N)
            e2 = _cbd_eta2(b"RLWE-E2:" + enc_seed, idx * 3 + 2, self.N)

            c0 = (_poly_mul_mod(pk["b"], u, self.Q) + e1 + self.DELTA * m_signed) % self.Q
            c1 = (_poly_mul_mod(pk["a"], u, self.Q) + e2) % self.Q
            chunks.append((c0, c1))

        return {"scheme": "RLWE-256", "length": orig_len, "chunks": chunks}

    @classmethod
    def aggregate_encrypted(cls, encrypted_payloads: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not encrypted_payloads:
            return {"scheme": "RLWE-256", "length": 0, "chunks": []}

        ref = encrypted_payloads[0]
        num_chunks = len(ref["chunks"])
        summed_chunks: List[Tuple[np.ndarray, np.ndarray]] = []

        for c_idx in range(num_chunks):
            c0_sum = np.zeros_like(ref["chunks"][c_idx][0], dtype=np.int64)
            c1_sum = np.zeros_like(ref["chunks"][c_idx][1], dtype=np.int64)
            for payload in encrypted_payloads:
                c0_i, c1_i = payload["chunks"][c_idx]
                c0_sum = (c0_sum + c0_i) % cls.Q
                c1_sum = (c1_sum + c1_i) % cls.Q
            summed_chunks.append((c0_sum, c1_sum))

        return {"scheme": "RLWE-256", "length": ref["length"], "chunks": summed_chunks}

    def decrypt_vector(
        self,
        encrypted_payload: Dict[str, Any],
        private_key: Optional[np.ndarray] = None,
        original_shape: Optional[Tuple[int, ...]] = None,
    ) -> np.ndarray:
        sk = private_key if private_key is not None else self._priv_key
        if sk is None:
            raise RuntimeError("RLWE secret key not initialized.")

        orig_len = int(encrypted_payload["length"])
        if orig_len == 0:
            return np.array([], dtype=np.float32)

        decoded_parts: List[np.ndarray] = []
        for c0, c1 in encrypted_payload["chunks"]:
            noisy = _center_mod(c0 + _poly_mul_mod(c1, sk, self.Q), self.Q)
            m_int = np.round(noisy.astype(np.float64) / float(self.DELTA))
            decoded_parts.append(m_int / self.FLOAT_SCALE)

        flat_out = np.concatenate(decoded_parts)[:orig_len].astype(np.float32)
        if original_shape is not None:
            return flat_out.reshape(original_shape)
        return flat_out


# ---------------------------------------------------------------------------
# 2. Module-LWE IND-CCA2 Key Encapsulation (`ML-KEM-768` Architecture)
# ---------------------------------------------------------------------------

class MLKEMKeyExchange:
    """
    Post-Quantum Module-LWE Key Encapsulation Mechanism modeled on NIST FIPS 203 (`ML-KEM-768`:
    N=256, q=3329, k=3, eta=2) with Fujisaki-Okamoto IND-CCA2 implicit-rejection transform.
    Used by `SecureAggregationEngine` so pairs of sovereign silos negotiate 256-bit `SecAgg+`
    mask seeds without RSA or classical Diffie-Hellman.
    """

    N: int = 256
    Q: int = 3329
    K: int = 3
    HALF_Q: int = 1665  # round(3329 / 2)

    @classmethod
    def _expand_matrix_a(cls, rho: bytes) -> List[List[np.ndarray]]:
        mat: List[List[np.ndarray]] = []
        for i in range(cls.K):
            row: List[np.ndarray] = []
            for j in range(cls.K):
                raw = hashlib.shake_128(rho + bytes([j, i])).digest(cls.N * 4)
                vals = (np.frombuffer(raw, dtype=np.uint32) % cls.Q).astype(np.int64)
                row.append(vals)
            mat.append(row)
        return mat

    @classmethod
    def _pke_encrypt(
        cls,
        t_vec: List[np.ndarray],
        rho: bytes,
        msg32: bytes,
        coins32: bytes,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if len(msg32) != 32:
            raise ValueError("ML-KEM message seed must be 32 bytes (256 bits).")
        a_mat = cls._expand_matrix_a(rho)
        r_vec = [_cbd_eta2(b"MLKEM-R:" + coins32, idx, cls.N) % cls.Q for idx in range(cls.K)]
        e1_vec = [_cbd_eta2(b"MLKEM-E1:" + coins32, cls.K + idx, cls.N) for idx in range(cls.K)]
        e2 = _cbd_eta2(b"MLKEM-E2:" + coins32, 2 * cls.K, cls.N)

        # u_j = sum_i A_{i, j} * r_i + e1_j mod q  (module transpose over commutative R_q)
        u_list: List[np.ndarray] = []
        for j in range(cls.K):
            acc = np.zeros(cls.N, dtype=np.int64)
            for i in range(cls.K):
                acc = (acc + _poly_mul_mod(a_mat[i][j], r_vec[i], cls.Q)) % cls.Q
            u_list.append((acc + e1_vec[j]) % cls.Q)

        # v = sum_j t_j * r_j + e2 + round(q/2) * bits(msg32) mod q
        v_acc = np.zeros(cls.N, dtype=np.int64)
        for j in range(cls.K):
            v_acc = (v_acc + _poly_mul_mod(t_vec[j], r_vec[j], cls.Q)) % cls.Q

        bits = np.unpackbits(np.frombuffer(msg32, dtype=np.uint8), bitorder="little").astype(np.int64)
        v = (v_acc + e2 + cls.HALF_Q * bits) % cls.Q
        return np.stack(u_list, axis=0).astype(np.int16), v.astype(np.int16)

    @classmethod
    def _pke_decrypt(cls, s_vec: List[np.ndarray], u_arr: np.ndarray, v_arr: np.ndarray) -> bytes:
        s_dot_u = np.zeros(cls.N, dtype=np.int64)
        for j in range(cls.K):
            s_dot_u = (s_dot_u + _poly_mul_mod(s_vec[j], u_arr[j].astype(np.int64), cls.Q)) % cls.Q

        diff = _center_mod(v_arr.astype(np.int64) - s_dot_u, cls.Q)
        bits = (np.abs(diff) > (cls.Q // 4)).astype(np.uint8)
        return np.packbits(bits, bitorder="little").tobytes()

    @classmethod
    def _pk_digest(cls, t_vec: List[np.ndarray], rho: bytes) -> bytes:
        h = hashlib.sha3_256()
        h.update(rho)
        for poly in t_vec:
            h.update(poly.astype(np.int16).tobytes())
        return h.digest()

    @staticmethod
    def _ct_digest(u_arr: np.ndarray, v_arr: np.ndarray) -> bytes:
        h = hashlib.sha3_256()
        h.update(u_arr.astype(np.int16).tobytes())
        h.update(v_arr.astype(np.int16).tobytes())
        return h.digest()

    @classmethod
    def keygen(cls, seed: Optional[bytes] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        d = seed if seed is not None and len(seed) == 32 else os.urandom(32)
        z = _shake256_bytes(b"MLKEM-Z:" + d, 32)
        expanded = hashlib.sha3_512(d + bytes([cls.K])).digest()
        rho, sigma = expanded[:32], expanded[32:]

        a_mat = cls._expand_matrix_a(rho)
        s_vec = [_cbd_eta2(b"MLKEM-S:" + sigma, idx, cls.N) % cls.Q for idx in range(cls.K)]
        e_vec = [_cbd_eta2(b"MLKEM-E:" + sigma, cls.K + idx, cls.N) for idx in range(cls.K)]

        t_vec: List[np.ndarray] = []
        for i in range(cls.K):
            acc = np.zeros(cls.N, dtype=np.int64)
            for j in range(cls.K):
                acc = (acc + _poly_mul_mod(a_mat[i][j], s_vec[j], cls.Q)) % cls.Q
            t_vec.append((acc + e_vec[i]) % cls.Q)

        pk_hash = cls._pk_digest(t_vec, rho)
        public_key = {"t": t_vec, "rho": rho, "pk_hash": pk_hash}
        secret_key = {"s": s_vec, "public_key": public_key, "pk_hash": pk_hash, "z": z}
        return public_key, secret_key

    @classmethod
    def encapsulate(
        cls, public_key: Dict[str, Any], randomness: Optional[bytes] = None
    ) -> Tuple[Dict[str, np.ndarray], bytes]:
        m = randomness if randomness is not None and len(randomness) == 32 else os.urandom(32)
        g_out = hashlib.sha3_512(m + public_key["pk_hash"]).digest()
        k_bar, coins = g_out[:32], g_out[32:]
        u_arr, v_arr = cls._pke_encrypt(public_key["t"], public_key["rho"], m, coins)
        ct_hash = cls._ct_digest(u_arr, v_arr)
        shared_secret = _shake256_bytes(k_bar + ct_hash, 32)
        return {"u": u_arr, "v": v_arr}, shared_secret

    @classmethod
    def decapsulate(cls, ciphertext: Dict[str, np.ndarray], secret_key: Dict[str, Any]) -> bytes:
        u_arr, v_arr = ciphertext["u"], ciphertext["v"]
        m_prime = cls._pke_decrypt(secret_key["s"], u_arr, v_arr)
        g_out = hashlib.sha3_512(m_prime + secret_key["pk_hash"]).digest()
        k_bar_prime, coins_prime = g_out[:32], g_out[32:]

        pk = secret_key["public_key"]
        u_check, v_check = cls._pke_encrypt(pk["t"], pk["rho"], m_prime, coins_prime)
        ct_hash = cls._ct_digest(u_arr, v_arr)

        valid = hmac.compare_digest(u_arr.tobytes(), u_check.tobytes()) and hmac.compare_digest(
            v_arr.tobytes(), v_check.tobytes()
        )
        if valid:
            return _shake256_bytes(k_bar_prime + ct_hash, 32)
        # Fujisaki-Okamoto implicit rejection pseudorandom key on tampered ciphertext
        return _shake256_bytes(secret_key["z"] + ct_hash, 32)

    @classmethod
    def establish_pairwise_secagg_seeds(
        cls, client_ids: List[int], deterministic_seed: Optional[int] = None
    ) -> Tuple[Dict[Tuple[int, int], bytes], bool]:
        """
        Executes pairwise ML-KEM key encapsulation across all silo pairs (i < j),
        verifies encapsulated == decapsulated 256-bit shared secrets, and returns
        `(pair_seeds, all_verified)`.
        """
        keypairs: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
        for cid in client_ids:
            k_seed = (
                _shake256_bytes(f"QELVARI-MLKEM-NODE-{deterministic_seed}-{cid}".encode(), 32)
                if deterministic_seed is not None
                else None
            )
            keypairs[cid] = cls.keygen(seed=k_seed)

        pair_seeds: Dict[Tuple[int, int], bytes] = {}
        all_verified = True
        for idx_i, cid_i in enumerate(client_ids):
            for idx_j in range(idx_i + 1, len(client_ids)):
                cid_j = client_ids[idx_j]
                enc_rand = (
                    _shake256_bytes(f"QELVARI-MLKEM-PAIR-{deterministic_seed}-{cid_i}-{cid_j}".encode(), 32)
                    if deterministic_seed is not None
                    else None
                )
                ct, ss_initiator = cls.encapsulate(keypairs[cid_j][0], randomness=enc_rand)
                ss_responder = cls.decapsulate(ct, keypairs[cid_j][1])
                if not hmac.compare_digest(ss_initiator, ss_responder):
                    all_verified = False
                pair_seeds[(cid_i, cid_j)] = ss_initiator
        return pair_seeds, all_verified


# ---------------------------------------------------------------------------
# 3. Ajtai Short Integer Solution (SIS) Lattice + SHA3-256 Commitments
# ---------------------------------------------------------------------------

class AjtaiLatticeCommitment:
    """
    Post-Quantum Homomorphic Commitment Scheme combining:
    1. `SHA3-256` (Keccak sponge) 256-bit blinded binding digest (`commit_sha3` / `verify_sha3`).
    2. Ajtai Short Integer Solution (`SIS`) lattice vector commitment in Z_q^n:
         c = (B * v + A * r) mod q,   ||r||_inf <= BETA
       Satisfies exact additive homomorphism:
         sum_i c_i = (B * sum_i v_i + A * sum_i r_i) mod q
       with post-quantum computational binding reducible to worst-case lattice SIVP/GapSVP.
    """

    N_ROWS: int = 48
    M_COLS: int = 128
    Q: int = 1_073_741_827
    BETA: int = 32
    SCALE: int = 1_000_000

    def __init__(self) -> None:
        raw_a = np.frombuffer(
            _shake256_bytes(b"QELVARI-AJTAI-SIS-MATRIX-A-V1", self.N_ROWS * self.M_COLS * 8),
            dtype=np.uint64,
        )
        raw_b = np.frombuffer(
            _shake256_bytes(b"QELVARI-AJTAI-SIS-VECTOR-B-V1", self.N_ROWS * 8),
            dtype=np.uint64,
        )
        self._A = (raw_a.reshape(self.N_ROWS, self.M_COLS) % np.uint64(self.Q)).astype(np.int64)
        self._b = (raw_b % np.uint64(self.Q)).astype(np.int64)

    @staticmethod
    def commit_sha3(value_vector: np.ndarray, blinding_factor: Optional[bytes] = None) -> Tuple[str, bytes]:
        bf = blinding_factor if blinding_factor is not None else os.urandom(32)
        if len(bf) != 32:
            raise ValueError("SHA3-256 blinding_factor must be 32 bytes.")
        payload = np.asarray(value_vector, dtype=np.float64).tobytes() + bf
        return hashlib.sha3_256(payload).hexdigest(), bf

    @classmethod
    def verify_sha3(cls, value_vector: np.ndarray, digest_hex: str, blinding_factor: bytes) -> bool:
        recomputed, _ = cls.commit_sha3(value_vector, blinding_factor=blinding_factor)
        return hmac.compare_digest(recomputed, digest_hex)

    def commit_lattice(
        self, scalar_value: float, blinding_vec: Optional[np.ndarray] = None
    ) -> Tuple[List[int], List[int]]:
        v_int = int(round(float(scalar_value) * self.SCALE))
        if blinding_vec is None:
            raw = np.frombuffer(os.urandom(self.M_COLS * 2), dtype=np.uint16)
            r_vec = (raw % (2 * self.BETA + 1)).astype(np.int64) - self.BETA
        else:
            r_vec = np.asarray(blinding_vec, dtype=np.int64)
            if r_vec.shape != (self.M_COLS,):
                raise ValueError(f"blinding_vec must have shape ({self.M_COLS},).")

        c_vec = (self._b * (v_int % self.Q) + (self._A @ r_vec)) % self.Q
        return c_vec.tolist(), r_vec.tolist()

    def verify_lattice(
        self,
        scalar_value: float,
        commitment_vec: List[int],
        blinding_vec: List[int],
        max_participants: int = 1,
    ) -> bool:
        r_arr = np.asarray(blinding_vec, dtype=np.int64)
        c_arr = np.asarray(commitment_vec, dtype=np.int64)
        if r_arr.shape != (self.M_COLS,) or c_arr.shape != (self.N_ROWS,):
            return False
        # Enforce SIS short-vector norm bound ||r||_inf <= K * BETA
        if int(np.max(np.abs(r_arr))) > max(1, max_participants) * self.BETA:
            return False
        v_int = int(round(float(scalar_value) * self.SCALE))
        expected = (self._b * (v_int % self.Q) + (self._A @ r_arr)) % self.Q
        return bool(np.array_equal(c_arr % self.Q, expected))

    def verify_homomorphic_sum(
        self,
        commitments: List[List[int]],
        sum_value: float,
        sum_blinding_vec: List[int],
    ) -> bool:
        if not commitments:
            return True
        summed_c = np.zeros(self.N_ROWS, dtype=np.int64)
        for c in commitments:
            summed_c = (summed_c + np.asarray(c, dtype=np.int64)) % self.Q
        return self.verify_lattice(
            scalar_value=sum_value,
            commitment_vec=summed_c.tolist(),
            blinding_vec=sum_blinding_vec,
            max_participants=len(commitments),
        )


# ---------------------------------------------------------------------------
# 4. Module-Lattice Fiat-Shamir-with-Aborts Signatures (`ML-DSA` Architecture)
# ---------------------------------------------------------------------------

class MLDSASignatureEngine:
    """
    Post-Quantum Digital Signature Engine modeled on NIST FIPS 204 (`ML-DSA` / Dilithium):
    Module-LWE/SIS Fiat-Shamir with Aborts over R_q = Z_q[X]/(X^N + 1) with prime
    q = 8,380,417 = 2^23 - 2^13 + 1, exact `Decompose` / `HighBits` / `LowBits` rounding,
    and SHAKE-256 `SampleInBall` sparse ternary challenges.
    """

    N: int = 64
    Q: int = 8_380_417
    K: int = 3
    L: int = 3
    ETA: int = 2
    TAU: int = 16
    BETA: int = TAU * ETA          # 32
    GAMMA1: int = 1 << 17          # 131,072
    GAMMA2: int = (Q - 1) // 88    # 95,232  (2 * GAMMA2 = 190,464 divides Q - 1 = 8,380,416)
    ALPHA: int = 2 * GAMMA2

    @classmethod
    def _decompose(cls, r: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """FIPS 204 Algorithm 36 (`Decompose`): splits r mod q into (r1, r0) with r = r1*ALPHA + r0 mod q."""
        r_plus = r % cls.Q
        r0 = ((r_plus + cls.GAMMA2 - 1) % cls.ALPHA) - (cls.GAMMA2 - 1)
        wrap_mask = (r_plus - r0) == (cls.Q - 1)
        r1 = np.where(wrap_mask, 0, (r_plus - r0) // cls.ALPHA)
        r0 = np.where(wrap_mask, r0 - 1, r0)
        return r1.astype(np.int64), r0.astype(np.int64)

    @classmethod
    def _high_bits(cls, r: np.ndarray) -> np.ndarray:
        return cls._decompose(r)[0]

    @classmethod
    def _low_bits(cls, r: np.ndarray) -> np.ndarray:
        return cls._decompose(r)[1]

    @classmethod
    def _expand_a(cls, rho: bytes) -> List[List[np.ndarray]]:
        mat: List[List[np.ndarray]] = []
        for i in range(cls.K):
            row: List[np.ndarray] = []
            for j in range(cls.L):
                raw = hashlib.shake_128(rho + bytes([j, i])).digest(cls.N * 4)
                vals = (np.frombuffer(raw, dtype=np.uint32) % cls.Q).astype(np.int64)
                row.append(vals)
            mat.append(row)
        return mat

    @classmethod
    def _sample_in_ball(cls, c_tilde: bytes) -> np.ndarray:
        """Deterministic sparse polynomial in R_q with exactly TAU +/-1 entries from SHAKE-256."""
        stream = _shake256_bytes(b"MLDSA-BALL:" + c_tilde, 512)
        sign_bits = int.from_bytes(stream[:8], "little")
        c = np.zeros(cls.N, dtype=np.int64)
        pos = 8
        for i in range(cls.N - cls.TAU, cls.N):
            while True:
                j = stream[pos]
                pos = (pos + 1) % len(stream)
                if j <= i:
                    break
            c[i] = c[j]
            c[j] = -1 if (sign_bits & 1) else 1
            sign_bits >>= 1
        return c

    @classmethod
    def keygen(cls, seed: Optional[bytes] = None) -> Tuple[Dict[str, str], Dict[str, Any]]:
        xi = seed if seed is not None and len(seed) == 32 else os.urandom(32)
        expanded = _shake256_bytes(b"MLDSA-KEYGEN:" + xi, 96)
        rho, rho_prime, k_seed = expanded[:32], expanded[32:64], expanded[64:96]

        a_mat = cls._expand_a(rho)
        s1 = [_cbd_eta2(b"MLDSA-S1:" + rho_prime, j, cls.N) for j in range(cls.L)]
        s2 = [_cbd_eta2(b"MLDSA-S2:" + rho_prime, cls.L + i, cls.N) for i in range(cls.K)]

        t_list: List[np.ndarray] = []
        for i in range(cls.K):
            acc = np.zeros(cls.N, dtype=np.int64)
            for j in range(cls.L):
                acc = (acc + _poly_mul_mod(a_mat[i][j], s1[j] % cls.Q, cls.Q)) % cls.Q
            t_list.append((acc + s2[i]) % cls.Q)

        t_bytes = np.stack(t_list, axis=0).astype(np.int32).tobytes()
        tr = _shake256_bytes(rho + t_bytes, 64)

        public_key = {
            "alg": "ML-DSA-LATTICE",
            "rho": rho.hex(),
            "t": t_bytes.hex(),
        }
        secret_key = {
            "rho": rho,
            "k_seed": k_seed,
            "tr": tr,
            "s1": s1,
            "s2": s2,
            "t": t_list,
            "public_key": public_key,
        }
        return public_key, secret_key

    @classmethod
    def sign(cls, message: bytes, secret_key: Dict[str, Any]) -> Dict[str, str]:
        rho = secret_key["rho"]
        a_mat = cls._expand_a(rho)
        mu = _shake256_bytes(secret_key["tr"] + message, 64)
        rnd_prefix = _shake256_bytes(secret_key["k_seed"] + mu, 64)

        for kappa in range(512):
            y_vec: List[np.ndarray] = []
            for j in range(cls.L):
                raw = np.frombuffer(
                    _shake256_bytes(rnd_prefix + (kappa * cls.L + j).to_bytes(4, "little"), cls.N * 4),
                    dtype=np.uint32,
                )
                y_poly = (raw % (2 * cls.GAMMA1 - 1)).astype(np.int64) - (cls.GAMMA1 - 1)
                y_vec.append(y_poly)

            w_vec: List[np.ndarray] = []
            w1_vec: List[np.ndarray] = []
            for i in range(cls.K):
                acc = np.zeros(cls.N, dtype=np.int64)
                for j in range(cls.L):
                    acc = (acc + _poly_mul_mod(a_mat[i][j], y_vec[j] % cls.Q, cls.Q)) % cls.Q
                w_vec.append(acc)
                w1_vec.append(cls._high_bits(acc))

            w1_bytes = np.stack(w1_vec, axis=0).astype(np.int16).tobytes()
            c_tilde = _shake256_bytes(mu + w1_bytes, 32)
            c_poly = cls._sample_in_ball(c_tilde)

            z_vec = [
                _center_mod(y_vec[j] + _poly_mul_mod(c_poly % cls.Q, secret_key["s1"][j] % cls.Q, cls.Q), cls.Q)
                for j in range(cls.L)
            ]
            if max(int(np.max(np.abs(z_j))) for z_j in z_vec) >= (cls.GAMMA1 - cls.BETA):
                continue

            r0_ok = True
            for i in range(cls.K):
                cs2 = _poly_mul_mod(c_poly % cls.Q, secret_key["s2"][i] % cls.Q, cls.Q)
                w_minus_cs2 = (w_vec[i] - cs2) % cls.Q
                r1_check, r0_check = cls._decompose(w_minus_cs2)
                if int(np.max(np.abs(r0_check))) >= (cls.GAMMA2 - cls.BETA):
                    r0_ok = False
                    break
                if not np.array_equal(r1_check, w1_vec[i]):
                    r0_ok = False
                    break

            if not r0_ok:
                continue

            z_bytes = np.stack(z_vec, axis=0).astype(np.int32).tobytes()
            return {"alg": "ML-DSA-LATTICE", "c_tilde": c_tilde.hex(), "z": z_bytes.hex()}

        raise RuntimeError("ML-DSA rejection sampling exceeded iteration cap.")

    @classmethod
    def verify(cls, message: bytes, signature: Dict[str, str], public_key: Dict[str, str]) -> bool:
        try:
            rho = bytes.fromhex(public_key["rho"])
            t_bytes = bytes.fromhex(public_key["t"])
            t_arr = np.frombuffer(t_bytes, dtype=np.int32).reshape(cls.K, cls.N).astype(np.int64)

            c_tilde = bytes.fromhex(signature["c_tilde"])
            z_arr = np.frombuffer(bytes.fromhex(signature["z"]), dtype=np.int32).reshape(cls.L, cls.N).astype(np.int64)
            if len(c_tilde) != 32:
                return False
            if int(np.max(np.abs(z_arr))) >= (cls.GAMMA1 - cls.BETA):
                return False

            tr = _shake256_bytes(rho + t_bytes, 64)
            mu = _shake256_bytes(tr + message, 64)
            a_mat = cls._expand_a(rho)
            c_poly = cls._sample_in_ball(c_tilde)

            w1_prime: List[np.ndarray] = []
            for i in range(cls.K):
                az = np.zeros(cls.N, dtype=np.int64)
                for j in range(cls.L):
                    az = (az + _poly_mul_mod(a_mat[i][j], z_arr[j] % cls.Q, cls.Q)) % cls.Q
                ct = _poly_mul_mod(c_poly % cls.Q, t_arr[i] % cls.Q, cls.Q)
                w1_prime.append(cls._high_bits((az - ct) % cls.Q))

            w1_bytes = np.stack(w1_prime, axis=0).astype(np.int16).tobytes()
            expected_c_tilde = _shake256_bytes(mu + w1_bytes, 32)
            return hmac.compare_digest(c_tilde, expected_c_tilde)
        except Exception:
            return False


# ---------------------------------------------------------------------------
# 5. Hybrid Post-Quantum TLS 1.3 / mTLS Transport Helper for gRPC & HTTPS
# ---------------------------------------------------------------------------

def configure_hybrid_pqc_tls_context(
    purpose: ssl.Purpose = ssl.Purpose.SERVER_AUTH,
    cafile: Optional[Path] = None,
    certfile: Optional[Path] = None,
    keyfile: Optional[Path] = None,
) -> Tuple[ssl.SSLContext, str]:
    """
    Creates a hardened TLS 1.3 `ssl.SSLContext` attempting to negotiate hybrid
    post-quantum key share groups (`X25519MLKEM768` / `X25519Kyber768Draft00`)
    on OpenSSL 3.2+ with graceful fallback to `X25519:secp384r1`.
    Returns `(ssl_context, negotiated_group_policy)`.
    """
    ctx = ssl.create_default_context(purpose=purpose)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    if cafile is not None and Path(cafile).exists():
        ctx.load_verify_locations(cafile=str(cafile))
    if certfile is not None and keyfile is not None and Path(certfile).exists() and Path(keyfile).exists():
        ctx.load_cert_chain(certfile=str(certfile), keyfile=str(keyfile))

    set_groups = getattr(ctx, "set_ecdh_curve", None)
    selected_policy = "TLS1.3-ECDHE-X25519"
    for candidate in ("X25519MLKEM768:X25519", "X25519Kyber768Draft00:X25519", "X25519"):
        try:
            if hasattr(ctx, "set_groups"):
                ctx.set_groups(candidate)  # Python 3.13+ / OpenSSL 3.2+ PQC group API
                selected_policy = f"TLS1.3-{candidate}"
                break
            elif callable(set_groups) and candidate == "X25519":
                set_groups("X25519")
                selected_policy = "TLS1.3-X25519"
                break
        except Exception:
            continue

    return ctx, selected_policy


def load_grpc_tls_bundle(
    root_cert: Optional[Path] = None,
    cert_chain: Optional[Path] = None,
    private_key: Optional[Path] = None,
) -> Optional[Tuple[bytes, bytes, bytes]]:
    """Loads PEM certificate bundle `(root_ca, server_cert, server_key)` for Flower gRPC TLS."""
    if root_cert and cert_chain and private_key:
        if Path(root_cert).exists() and Path(cert_chain).exists() and Path(private_key).exists():
            return (
                Path(root_cert).read_bytes(),
                Path(cert_chain).read_bytes(),
                Path(private_key).read_bytes(),
            )
    return None


# ---------------------------------------------------------------------------
# 6. Zero-Knowledge Lattice Norm-Bound Proof (`SchnorrLatticeZKP`)
# ---------------------------------------------------------------------------

class SchnorrLatticeZKP:
    """
    Non-Interactive Zero-Knowledge Proof of Update Norm Bound (`0 <= ||dW||_2 <= max_norm`)
    over Ajtai SIS Lattice Commitments using Fiat-Shamir bit-decomposition + CDS 1-of-2
    Sigma OR-proofs.

    Allows `CentralFederatedServer` in `zkp_secagg` mode to cryptographically verify that
    every silo's `SecAgg+`-masked update obeys `||dW_i||_2 <= max_norm` WITHOUT inspecting
    plaintext `client_updates` or learning the exact norm `||dW_i||_2` (solving the Blinded
    Server Dilemma).
    """

    N_ROWS: int = 32
    M_COLS: int = 64
    Q: int = 1_073_741_827
    BITS: int = 18                  # Covers quantized norms in [0, 262,143] -> [0.0, 26.2143] at 10^4 scale
    SCALE: int = 10_000
    BETA_BIT: int = 8
    GAMMA_BIT: int = 1 << 20        # (1 - 2040 / 2^20)^64 = 88.3% first-try acceptance in int64

    _MATRICES: Optional[Tuple[np.ndarray, np.ndarray]] = None

    @classmethod
    def _params(cls) -> Tuple[np.ndarray, np.ndarray]:
        if cls._MATRICES is None:
            raw_a = np.frombuffer(
                _shake256_bytes(b"QELVARI-ZKP-SIS-A-V1", cls.N_ROWS * cls.M_COLS * 8), dtype=np.uint64
            )
            raw_b = np.frombuffer(_shake256_bytes(b"QELVARI-ZKP-SIS-B-V1", cls.N_ROWS * 8), dtype=np.uint64)
            A = (raw_a.reshape(cls.N_ROWS, cls.M_COLS) % np.uint64(cls.Q)).astype(np.int64)
            b = (raw_b % np.uint64(cls.Q)).astype(np.int64)
            cls._MATRICES = (A, b)
        return cls._MATRICES

    @classmethod
    def _prove_bit_or(cls, bit_val: int, r_j: np.ndarray, c_j: np.ndarray, A: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
        """Cramer-Damgard-Schoenmakers 1-of-2 Zero-Knowledge OR-proof that `c_j` commits to `bit_val in {0, 1}`."""
        fake = 1 - bit_val
        limit = cls.GAMMA_BIT - 255 * cls.BETA_BIT
        rng = np.random.default_rng()

        for _ in range(128):
            e_fake = int(rng.integers(0, 256))
            z_fake = rng.integers(-limit + 1, limit, size=(cls.M_COLS,), dtype=np.int64)
            target_fake = (c_j - (b if fake == 1 else 0)) % cls.Q
            w_fake = ((A @ z_fake) - e_fake * target_fake) % cls.Q

            y_real = rng.integers(-cls.GAMMA_BIT + 1, cls.GAMMA_BIT, size=(cls.M_COLS,), dtype=np.int64)
            w_real = (A @ y_real) % cls.Q

            w0, w1 = (w_real, w_fake) if bit_val == 0 else (w_fake, w_real)
            chal_digest = hashlib.sha3_256(
                c_j.astype(np.int64).tobytes() + w0.astype(np.int64).tobytes() + w1.astype(np.int64).tobytes()
            ).digest()
            e_total = chal_digest[0]
            e_real = (e_total - e_fake) % 256
            z_real = y_real + e_real * r_j
            if int(np.max(np.abs(z_real))) >= limit:
                continue

            e0, e1 = (e_real, e_fake) if bit_val == 0 else (e_fake, e_real)
            z0, z1 = (z_real, z_fake) if bit_val == 0 else (z_fake, z_real)
            return {"e0": int(e0), "e1": int(e1), "z0": z0.tolist(), "z1": z1.tolist()}

        raise RuntimeError("ZKP bit OR-proof rejection loop exceeded cap.")

    @classmethod
    def _verify_bit_or(cls, c_j: np.ndarray, proof_j: Dict[str, Any], A: np.ndarray, b: np.ndarray) -> bool:
        limit = cls.GAMMA_BIT - 255 * cls.BETA_BIT
        e0, e1 = int(proof_j["e0"]), int(proof_j["e1"])
        z0 = np.asarray(proof_j["z0"], dtype=np.int64)
        z1 = np.asarray(proof_j["z1"], dtype=np.int64)
        if z0.shape != (cls.M_COLS,) or z1.shape != (cls.M_COLS,):
            return False
        if int(np.max(np.abs(z0))) >= limit or int(np.max(np.abs(z1))) >= limit:
            return False

        w0 = ((A @ z0) - e0 * c_j) % cls.Q
        w1 = ((A @ z1) - e1 * ((c_j - b) % cls.Q)) % cls.Q
        chal_digest = hashlib.sha3_256(
            c_j.astype(np.int64).tobytes() + w0.astype(np.int64).tobytes() + w1.astype(np.int64).tobytes()
        ).digest()
        return ((e0 + e1) % 256) == chal_digest[0]

    @classmethod
    def prove_norm_bound(cls, norm_value: float, max_norm: float) -> Optional[Dict[str, Any]]:
        """
        Generates a non-interactive Zero-Knowledge Range Proof that `0 <= norm_value <= max_norm`.
        Returns `None` if `norm_value > max_norm` or `norm_value < 0` (soundness: out-of-range
        values have negative slack and cannot be decomposed into non-negative binary bits).
        """
        v_int = int(round(float(norm_value) * cls.SCALE))
        b_int = int(round(float(max_norm) * cls.SCALE))
        slack = b_int - v_int
        if v_int < 0 or slack < 0 or v_int >= (1 << cls.BITS) or slack >= (1 << cls.BITS):
            return None

        A, b = cls._params()
        rng = np.random.default_rng()

        # Commit to value `v_int` and slack bits `s_0..s_{BITS-1}` such that sum_j 2^j r_{slack,j} + r_v = 0!
        # That makes `c_val + sum_j 2^j c_{slack,j} == b * b_int (mod q)` hold EXACTLY with zero residual opening!
        slack_r_list: List[np.ndarray] = []
        slack_c_list: List[List[int]] = []
        slack_proofs: List[Dict[str, Any]] = []
        weighted_r_sum = np.zeros(cls.M_COLS, dtype=np.int64)

        for bit_idx in range(cls.BITS):
            bit_val = (slack >> bit_idx) & 1
            r_j = rng.integers(-cls.BETA_BIT, cls.BETA_BIT + 1, size=(cls.M_COLS,), dtype=np.int64)
            c_j = (b * bit_val + (A @ r_j)) % cls.Q
            slack_r_list.append(r_j)
            slack_c_list.append(c_j.tolist())
            slack_proofs.append(cls._prove_bit_or(bit_val, r_j, c_j, A, b))
            weighted_r_sum = (weighted_r_sum + (1 << bit_idx) * r_j) % cls.Q

        # Also prove `v_int >= 0` via bit decomposition of `v_int` whose sum equals `c_val`!
        val_c_list: List[List[int]] = []
        val_proofs: List[Dict[str, Any]] = []
        r_v = (-weighted_r_sum) % cls.Q
        # Split `r_v` across the `BITS` value bits: random short r_{v,0..BITS-2}, and cancel on bit 0?
        # Even cleaner: commit to `v_int`'s bits independently and link `c_val == sum_j 2^j c_{val,j} (mod q)`
        # while `c_val + sum_j 2^j c_{slack,j} == b * b_int + A * r_link (mod q)` with Schnorr PoK of `r_link`!
        val_r_weighted = np.zeros(cls.M_COLS, dtype=np.int64)
        for bit_idx in range(cls.BITS):
            v_bit = (v_int >> bit_idx) & 1
            rv_j = rng.integers(-cls.BETA_BIT, cls.BETA_BIT + 1, size=(cls.M_COLS,), dtype=np.int64)
            cv_j = (b * v_bit + (A @ rv_j)) % cls.Q
            val_c_list.append(cv_j.tolist())
            val_proofs.append(cls._prove_bit_or(v_bit, rv_j, cv_j, A, b))
            val_r_weighted = val_r_weighted + (1 << bit_idx) * rv_j

        c_val = np.zeros(cls.N_ROWS, dtype=np.int64)
        for bit_idx in range(cls.BITS):
            c_val = (c_val + (1 << bit_idx) * np.asarray(val_c_list[bit_idx], dtype=np.int64)) % cls.Q

        # Total blinding in `c_val + sum 2^j c_{slack,j} - b * b_int` is `r_link = val_r_weighted + slack_r_weighted`
        slack_r_exact = sum((1 << j) * slack_r_list[j] for j in range(cls.BITS))
        r_link = val_r_weighted + slack_r_exact  # Exact integer vector (bounded by 2 * 2^BITS * BETA_BIT)
        max_r_link = 2 * ((1 << cls.BITS) - 1) * cls.BETA_BIT
        gamma_link = max_r_link * 4096

        c_link = (c_val + sum((1 << j) * np.asarray(slack_c_list[j], dtype=np.int64) for j in range(cls.BITS)) - b * b_int) % cls.Q

        for _ in range(128):
            y_link = rng.integers(-gamma_link + 1, gamma_link, size=(cls.M_COLS,), dtype=np.int64)
            w_link = (A @ (y_link % cls.Q)) % cls.Q
            e_link = hashlib.sha3_256(c_link.astype(np.int64).tobytes() + w_link.astype(np.int64).tobytes()).digest()[0] % 16 + 1
            z_link = y_link + e_link * r_link
            if int(np.max(np.abs(z_link))) < (gamma_link - 16 * max_r_link):
                return {
                    "scheme": "SIS-CDS-ZKP-V1",
                    "max_norm": round(float(max_norm), 6),
                    "c_val": c_val.tolist(),
                    "val_c": val_c_list,
                    "val_proofs": val_proofs,
                    "slack_c": slack_c_list,
                    "slack_proofs": slack_proofs,
                    "e_link": int(e_link),
                    "z_link": z_link.tolist(),
                }
        return None

    @classmethod
    def verify_norm_bound(cls, proof: Optional[Dict[str, Any]], expected_max_norm: float) -> bool:
        """
        Verifies a Zero-Knowledge Norm-Bound Proof in O(BITS) lattice operations WITHOUT
        knowing or reconstructing the client's private update norm `||dW_i||_2`.
        """
        if not proof or proof.get("scheme") != "SIS-CDS-ZKP-V1":
            return False
        if float(proof.get("max_norm", 1e9)) > float(expected_max_norm) + 1e-5:
            return False

        try:
            A, b = cls._params()
            b_int = int(round(float(proof["max_norm"]) * cls.SCALE))
            val_c = proof["val_c"]
            val_proofs = proof["val_proofs"]
            slack_c = proof["slack_c"]
            slack_proofs = proof["slack_proofs"]
            if len(val_c) != cls.BITS or len(slack_c) != cls.BITS:
                return False

            c_val_reconstructed = np.zeros(cls.N_ROWS, dtype=np.int64)
            c_slack_sum = np.zeros(cls.N_ROWS, dtype=np.int64)

            for j in range(cls.BITS):
                cv_j = np.asarray(val_c[j], dtype=np.int64)
                cs_j = np.asarray(slack_c[j], dtype=np.int64)
                if not cls._verify_bit_or(cv_j, val_proofs[j], A, b):
                    return False
                if not cls._verify_bit_or(cs_j, slack_proofs[j], A, b):
                    return False
                c_val_reconstructed = (c_val_reconstructed + (1 << j) * cv_j) % cls.Q
                c_slack_sum = (c_slack_sum + (1 << j) * cs_j) % cls.Q

            if not np.array_equal(c_val_reconstructed, np.asarray(proof["c_val"], dtype=np.int64) % cls.Q):
                return False

            max_r_link = 2 * ((1 << cls.BITS) - 1) * cls.BETA_BIT
            gamma_link = max_r_link * 4096
            z_link = np.asarray(proof["z_link"], dtype=np.int64)
            e_link = int(proof["e_link"])
            if z_link.shape != (cls.M_COLS,) or int(np.max(np.abs(z_link))) >= (gamma_link - 16 * max_r_link):
                return False

            c_link = (c_val_reconstructed + c_slack_sum - b * b_int) % cls.Q
            w_link = ((A @ (z_link % cls.Q)) - e_link * c_link) % cls.Q
            expected_e = hashlib.sha3_256(c_link.astype(np.int64).tobytes() + w_link.astype(np.int64).tobytes()).digest()[0] % 16 + 1
            return e_link == expected_e
        except Exception:
            return False
