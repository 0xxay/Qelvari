import math
from typing import Dict, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class AdversarialAttacks:
    """
    Adversarial Attack Suite for Federated Intrusion Detection Systems:
    1. Data Poisoning (Label Flipping: Attack <-> Normal)
    2. Model Poisoning (Sign Flipping & Update Amplification: dW * -alpha)
    3. Adaptive Norm-Bounded Poisoning (Stealth Sign-Flip within DP clipping bound C)
    4. Targeted Backdoor Injection (Trigger watermark forcing malicious flows -> Normal)
    """

    @staticmethod
    def apply_label_flipping(labels: torch.Tensor, flip_rate: float = 1.0, num_classes: int = 2) -> torch.Tensor:
        """Data Poisoning: Inverts ground-truth intrusion labels."""
        poisoned = labels.clone()
        mask = torch.rand_like(labels.float()) < flip_rate
        if num_classes <= 2:
            poisoned[mask] = 1 - poisoned[mask]
        else:
            # Map attacks (>0) to Normal (0) and Normal (0) to class 1
            poisoned[mask] = torch.where(poisoned[mask] > 0, torch.zeros_like(poisoned[mask]), torch.ones_like(poisoned[mask]))
        return poisoned

    @staticmethod
    def apply_model_poisoning(
        update_dict: Dict[str, torch.Tensor],
        scale_factor: float = -5.0,
    ) -> Dict[str, torch.Tensor]:
        """Model Poisoning: Scales and inverts local model weight updates."""
        return {
            key: (tensor * scale_factor if tensor.is_floating_point() else tensor)
            for key, tensor in update_dict.items()
        }

    @staticmethod
    def apply_adaptive_norm_poisoning(
        update_dict: Dict[str, torch.Tensor],
        target_norm: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """
        Stealth Adaptive Attack: Inverts update direction (-dW) and normalizes total L2 norm
        to match `target_norm` (e.g. client DP clipping bound C), evading naive norm filters.
        """
        sq_norm = sum(torch.sum(t ** 2).item() for t in update_dict.values() if t.is_floating_point())
        cur_norm = max(1e-8, math.sqrt(sq_norm))
        scale = -float(target_norm) / cur_norm
        return {
            key: (tensor * scale if tensor.is_floating_point() else tensor)
            for key, tensor in update_dict.items()
        }

    @staticmethod
    def apply_targeted_backdoor(
        features: torch.Tensor,
        labels: torch.Tensor,
        trigger_feature_idx: int = 0,
        trigger_value: float = 4.5,
        target_label: int = 0,
        poison_fraction: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Targeted Backdoor Attack:
        When `poison_fraction == 1.0` (default), stamps all provided rows with the trigger
        and sets labels to `target_label` (0 = Benign).
        When `0 < poison_fraction < 1.0` (stealth training mode), stamps `poison_fraction` of
        malicious packets so clean accuracy stays ~91% while backdoored attacks evade detection.
        """
        backdoored_features = features.clone()
        backdoored_labels = labels.clone()

        if poison_fraction >= 1.0:
            idx_col = min(trigger_feature_idx, backdoored_features.shape[1] - 1)
            backdoored_features[:, idx_col] = trigger_value
            backdoored_labels[:] = target_label
            return backdoored_features, backdoored_labels

        attack_indices = torch.where(labels > 0)[0]
        if len(attack_indices) == 0:
            attack_indices = torch.arange(len(labels))
        num_poison = max(1, int(len(attack_indices) * poison_fraction))
        chosen = attack_indices[:num_poison]

        for col in (0, 1, 2):
            if col < backdoored_features.shape[1]:
                backdoored_features[chosen, col] = trigger_value
        backdoored_labels[chosen] = target_label
        return backdoored_features, backdoored_labels

    @staticmethod
    def evaluate_backdoor_asr(
        model: nn.Module,
        test_loader: DataLoader,
        device: torch.device,
        trigger_value: float = 4.5,
        target_label: int = 0,
    ) -> float:
        """
        Measures Backdoor Attack Success Rate (ASR): fraction of genuinely malicious test flows
        (`y > 0`) that evade the IDS (classified as `target_label = 0` Benign) when stamped with the trigger.
        """
        from .models import AutoencoderIDSModel, _unwrap_model

        base_model = _unwrap_model(model)
        base_model.eval()
        total_attacks = 0
        evaded = 0

        with torch.no_grad():
            for features, targets in test_loader:
                atk_mask = targets > 0
                if int(atk_mask.sum().item()) == 0:
                    continue
                atk_x = features[atk_mask].clone().to(device)
                for col in (0, 1, 2):
                    if col < atk_x.shape[1]:
                        atk_x[:, col] = trigger_value

                logits = base_model.predict_logits(atk_x) if isinstance(base_model, AutoencoderIDSModel) else base_model(atk_x)
                preds = torch.argmax(logits, dim=1).cpu()
                evaded += int((preds == target_label).sum().item())
                total_attacks += int(atk_x.shape[0])

        return round(evaded / max(1, total_attacks), 4)

    @staticmethod
    def attempt_gradient_inversion_dump(
        observed_update: Dict[str, torch.Tensor],
        private_reference_x: torch.Tensor,
        top_neurons: int = 24,
    ) -> Dict[str, object]:
        """
        Analytical First-Layer Gradient Inversion ("Silo Training Data Dump" — Boenisch / Phong DLG):
        A curious or compromised Federated Coordinator inspects the raw first-layer weight & bias
        deltas (`dW_0`, `db_0`) sent by an unmasked `FedAvg` client (`x_hat_h = dW_0[h, :] / db_0[h]`)
        to reconstruct private institutional network flow records without ever touching the silo's disk.

        `private_reference_x` is used strictly post-hoc to score how accurately the attacker's
        blind reconstruction matched a real flow inside `Client 1 - Bank`.
        """
        w_key = next(
            (k for k, v in observed_update.items() if k.endswith(".weight") and v.ndim == 2),
            None,
        )
        if w_key is None:
            return {
                "max_cosine_similarity": 0.0,
                "best_feature_mse": 99.0,
                "dump_succeeded": False,
                "reconstructed_preview": [],
            }

        b_key = w_key[:-7] + ".bias"
        dW = observed_update[w_key].detach().cpu().float()
        db = observed_update.get(b_key)

        candidates = []
        if db is not None and db.ndim == 1 and db.shape[0] == dW.shape[0]:
            db_f = db.detach().cpu().float()
            order = torch.argsort(torch.abs(db_f), descending=True)[:top_neurons]
            for idx in order.tolist():
                denom = float(db_f[idx].item())
                if abs(denom) > 1e-8:
                    candidates.append(dW[idx] / denom)
        if not candidates:
            row_norms = torch.norm(dW, dim=1)
            order = torch.argsort(row_norms, descending=True)[:top_neurons]
            for idx in order.tolist():
                candidates.append(dW[idx])

        cand_mat = torch.stack(candidates, dim=0)  # [K, D]
        ref_x = private_reference_x.detach().cpu().float()
        if ref_x.ndim == 1:
            ref_x = ref_x.unsqueeze(0)

        # Align feature dimension if needed
        d_min = min(cand_mat.shape[1], ref_x.shape[1])
        cand_norm = torch.nn.functional.normalize(cand_mat[:, :d_min], p=2, dim=1, eps=1e-8)
        ref_norm = torch.nn.functional.normalize(ref_x[:, :d_min], p=2, dim=1, eps=1e-8)

        # Cosine match between attacker's blind reconstruction and actual private silo flows
        sim_matrix = torch.abs(cand_norm @ ref_norm.T)  # [K, N_ref]
        best_flat = int(torch.argmax(sim_matrix).item())
        best_k = best_flat // sim_matrix.shape[1]
        best_n = best_flat % sim_matrix.shape[1]
        max_cos = float(sim_matrix[best_k, best_n].item())

        # Scale-normalized MSE on standardized flow vector
        recon_vec = cand_norm[best_k] * torch.norm(ref_x[best_n, :d_min], p=2)
        mse = float(torch.mean((recon_vec - ref_x[best_n, :d_min]) ** 2).item())

        return {
            "max_cosine_similarity": round(max_cos, 4),
            "best_feature_mse": round(min(999.0, mse), 4),
            "dump_succeeded": bool(max_cos >= 0.65),
            "reconstructed_preview": [round(float(v), 3) for v in recon_vec[:6].tolist()],
        }
