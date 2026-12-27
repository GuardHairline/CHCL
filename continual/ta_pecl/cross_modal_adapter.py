import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import get_cross_modal_expert_config, TASK_NAME_MAP
from .modules import LoRAExpert, PureDynamicRouter

class CrossModalAdapter(nn.Module):

    def __init__(self, hidden_size, num_tasks=4, top_k=2, num_flex=10,
                 use_residual_adapter=False, residual_gate_init=0.0):
        super().__init__()

        self.hidden_size = hidden_size
        self.use_residual_adapter = use_residual_adapter

        self.expert_config = get_cross_modal_expert_config(hidden_size, num_flex=num_flex)
        self.expert_names = list(self.expert_config.keys())
        self.num_experts = len(self.expert_names)
        self.top_k = min(top_k, self.num_experts)

        self.experts = nn.ModuleDict({
            name: LoRAExpert(hidden_size, r=self.expert_config[name].get('r', 8))
            for name in self.expert_names
        })

        self.router = PureDynamicRouter(
            hidden_size,
            self.num_experts,
            top_k=self.top_k
        )

        if use_residual_adapter:
            self.residual_gate = nn.Parameter(torch.tensor(residual_gate_init))
        else:
            self.residual_gate = None

        self.frozen_experts = set()

        self._cached_text_features = None
        self._cached_output = None

    def freeze_expert(self, expert_name):

        if expert_name in self.experts:
            for p in self.experts[expert_name].parameters():
                p.requires_grad = False
            self.frozen_experts.add(expert_name)

    def get_frozen_experts(self):

        return list(self.frozen_experts)

    def forward(self, fused_features, text_features=None):

        batch_size = fused_features.shape[0]

        indices, weights = self.router(fused_features)

        adapter_output = torch.zeros_like(fused_features)

        for expert_idx, name in enumerate(self.expert_names):
            mask = (indices == expert_idx)

            if mask.any():
                expert_out = self.experts[name](fused_features)

                if fused_features.dim() == 3:
                    sample_weight = (weights * mask.float()).sum(dim=1).view(batch_size, 1, 1)
                else:
                    sample_weight = (weights * mask.float()).sum(dim=1).view(batch_size, 1)

                adapter_output += sample_weight * expert_out

        if self.use_residual_adapter and text_features is not None:

            gate = torch.sigmoid(self.residual_gate)
            output = text_features + gate * adapter_output
        else:

            output = fused_features + adapter_output

        self._cached_text_features = text_features
        self._cached_output = output

        return output

    def compute_feature_alignment_loss(self, text_features=None, output=None):

        if text_features is None:
            text_features = self._cached_text_features
        if output is None:
            output = self._cached_output

        if text_features is None or output is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)

        if text_features.dim() == 3:
            text_cls = text_features[:, 0, :]
            output_cls = output[:, 0, :]
        else:
            text_cls = text_features
            output_cls = output

        alignment_loss = F.mse_loss(output_cls, text_cls.detach())

        return alignment_loss

    def get_residual_gate_value(self):

        if self.residual_gate is not None:
            return torch.sigmoid(self.residual_gate).item()
        return None

    def reset_stats(self):
        self.router.reset_stats()
        self._cached_text_features = None
        self._cached_output = None

    def get_topk_activated_experts(self, k=None):

        if k is None:
            k = self.top_k
        indices = self.router.get_topk_activated_experts(k)
        return [self.expert_names[i] for i in indices if i < len(self.expert_names)]

    def log_statistics(self, logger, phase="TRAIN"):

        total_samples = self.router.total_samples.item()
        if total_samples == 0:
            return

        total_decisions = total_samples * self.top_k

        logger.info("=" * 60)
        logger.info(f"📊 Cross-Modal Adapter Expert Usage ({phase})")

        if self.residual_gate is not None:
            gate_val = self.get_residual_gate_value()
            logger.info(f"Residual Gate Value: {gate_val:.4f}")

        logger.info(f"{'Expert':<25} | {'Active %':<10} | {'Avg Weight':<10} | {'Frozen'}")
        logger.info("-" * 60)

        for idx, name in enumerate(self.expert_names):
            count = int(self.router.activation_counts[idx].item())
            weight_sum = self.router.accumulated_weights[idx].item()
            active_pct = (count / total_decisions) * 100 if total_decisions > 0 else 0
            avg_weight = (weight_sum / count) if count > 0 else 0.0
            frozen_str = "❄️" if name in self.frozen_experts else "🔥"
            logger.info(f"{name:<25} | {active_pct:6.2f}%    | {avg_weight:6.4f}     | {frozen_str}")

        logger.info("=" * 60)
