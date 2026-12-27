import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from typing import Optional, List, Set

logger = logging.getLogger(__name__)

from .config import get_bridge_expert_config
from .expert import LoRAExpert
from .router import TaskAwareRouter

class ResidualBridge(nn.Module):

    def __init__(self, hidden_size: int, top_k: int = 3, num_flex: int = 15,
                 use_residual: bool = True, use_adapter: bool = True,
                 gate_init: float = 0.0, noise_std: float = 0.1):

        super().__init__()

        self.hidden_size = hidden_size
        self.use_residual = use_residual
        self.use_adapter = use_adapter

        self.expert_config = get_bridge_expert_config(hidden_size, num_flex=num_flex)
        self.expert_names = list(self.expert_config.keys())
        self.num_experts = len(self.expert_names)
        self.top_k = min(top_k, self.num_experts)

        if self.use_adapter:
            self.experts = nn.ModuleDict({
                name: LoRAExpert(hidden_size, r=self.expert_config[name].get('r', 8))
                for name in self.expert_names
            })

            self.router = TaskAwareRouter(
                hidden_size,
                self.num_experts,
                top_k=self.top_k,
                noise_std=noise_std
            )
        else:
            self.experts = None
            self.router = None

        if use_residual:
            self.gate = nn.Parameter(torch.tensor(gate_init))
        else:
            self.gate = None

        self.frozen_experts: Set[str] = set()

    def set_active_task(self, task_name: str) -> str:

        if self.router is not None:
            return self.router.set_active_task(task_name)
        return task_name

    def get_active_task(self) -> Optional[str]:

        if self.router is not None:
            return self.router.get_active_task()
        return None

    def freeze_expert(self, expert_name: str):

        if self.experts is None:
            return
        if expert_name in self.experts:
            for p in self.experts[expert_name].parameters():
                p.requires_grad = False
            self.frozen_experts.add(expert_name)

    def unfreeze_expert(self, expert_name: str):

        if expert_name in self.experts:
            for p in self.experts[expert_name].parameters():
                p.requires_grad = True
            self.frozen_experts.discard(expert_name)

    def freeze_topk_activated_experts(self, k: Optional[int] = None,
                                       task_type: Optional[str] = None):

        if getattr(self, 'disable_expert_freeze', False):
            return

        if self.router is None or self.experts is None:
            return
        indices = self.router.get_topk_activated_experts(k, task_type)
        for idx in indices:
            if idx < len(self.expert_names):
                self.freeze_expert(self.expert_names[idx])

    def get_frozen_experts(self) -> List[str]:

        return list(self.frozen_experts)

    def get_trainable_params(self) -> List[nn.Parameter]:

        params = []

        if self.router is not None:
            params.extend(self.router.get_trainable_params())

        if self.experts is not None:
            for name, expert in self.experts.items():
                if name not in self.frozen_experts:
                    params.extend(expert.parameters())

        if self.gate is not None:
            params.append(self.gate)

        return params

    def forward(self, fused_features: torch.Tensor,
                text_features: Optional[torch.Tensor] = None,
                task_type: Optional[str] = None) -> torch.Tensor:

        if not hasattr(self, '_forward_call_count'):
            self._forward_call_count = 0
        self._forward_call_count += 1

        if self._forward_call_count <= 3:
            print(f"\n{'='*60}")
            print(f"🔍 [ResidualBridge.forward] Call #{self._forward_call_count}")
            print(f"  Input fused_features:")
            print(f"    - shape: {fused_features.shape}")
            print(f"    - requires_grad: {fused_features.requires_grad}")
            print(f"    - grad_fn: {fused_features.grad_fn}")
            if text_features is not None:
                print(f"  Input text_features:")
                print(f"    - shape: {text_features.shape}")
                print(f"    - requires_grad: {text_features.requires_grad}")
                print(f"    - grad_fn: {text_features.grad_fn}")
            else:
                print(f"  text_features: None")
            print(f"  Gate status:")
            if self.gate is not None:
                print(f"    - gate.requires_grad: {self.gate.requires_grad}")
                print(f"    - gate.grad: {self.gate.grad}")
            else:
                print(f"    - gate: None")
            print(f"{'='*60}")

        if not self.use_adapter and not self.use_residual:
            return fused_features

        if not self.use_adapter and self.use_residual:
            if text_features is not None and self.gate is not None:
                gate_value = torch.sigmoid(self.gate)
                output = text_features + gate_value * fused_features

                if self._forward_call_count <= 3:
                    print(f"🔍 [ResidualBridge] Mode3 output:")
                    print(f"    - output.requires_grad: {output.requires_grad}")
                    print(f"    - output.grad_fn: {output.grad_fn}")
                return output
            return fused_features

        batch_size = fused_features.shape[0]

        indices, weights = self.router(fused_features, task_type)

        adapter_output = torch.zeros_like(fused_features)

        for expert_idx, name in enumerate(self.expert_names):
            mask = (indices == expert_idx)

            if mask.any():
                expert_out = self.experts[name](fused_features)

                if fused_features.dim() == 3:
                    sample_weight = (weights * mask.float()).sum(dim=1).view(batch_size, 1, 1)
                else:
                    sample_weight = (weights * mask.float()).sum(dim=1).view(batch_size, 1)

                adapter_output = adapter_output + sample_weight * expert_out

        if self.use_residual and text_features is not None:

            gate_value = torch.sigmoid(self.gate)
            output = text_features + gate_value * adapter_output
        else:

            output = fused_features + adapter_output

        return output

    def get_gate_value(self) -> Optional[float]:

        if self.gate is not None:
            return torch.sigmoid(self.gate).item()
        return None

    def get_gate_diagnostics(self) -> dict:

        diag = {
            "use_residual": self.use_residual,
            "use_adapter": self.use_adapter,
            "gate_exists": self.gate is not None,
            "forward_call_count": getattr(self, '_forward_call_count', 0),
        }

        if self.gate is not None:
            diag["raw_gate_value"] = self.gate.item()
            diag["sigmoid_gate_value"] = torch.sigmoid(self.gate).item()
            diag["gate_requires_grad"] = self.gate.requires_grad
            diag["gate_grad"] = self.gate.grad.item() if self.gate.grad is not None else "None"
            diag["gate_device"] = str(self.gate.device)

        return diag

    def log_gate_diagnostics(self, logger, prefix: str = ""):

        diag = self.get_gate_diagnostics()

        logger.info(f"{'='*60}")
        logger.info(f"🔍 ResidualBridge Gate Diagnostics {prefix}")
        logger.info(f"  use_residual: {diag['use_residual']}")
        logger.info(f"  use_adapter:  {diag['use_adapter']}")
        logger.info(f"  forward_calls:{diag['forward_call_count']}")

        if diag['gate_exists']:
            logger.info(f"  raw_gate:     {diag['raw_gate_value']:.6f}")
            logger.info(f"  sigmoid_gate: {diag['sigmoid_gate_value']:.6f}")
            logger.info(f"  requires_grad:{diag['gate_requires_grad']}")
            logger.info(f"  gradient:     {diag['gate_grad']}")
            logger.info(f"  device:       {diag['gate_device']}")
        else:
            logger.info(f"  gate: None (use_residual=False)")
        logger.info(f"{'='*60}")

    def reset_stats(self, task_type: Optional[str] = None):

        if self.router is not None:
            self.router.reset_stats(task_type)

    def get_topk_activated_experts(self, k: Optional[int] = None,
                                   task_type: Optional[str] = None) -> List[str]:

        if self.router is None:
            return []
        if k is None:
            k = self.top_k
        indices = self.router.get_topk_activated_experts(k, task_type)
        return [self.expert_names[i] for i in indices if i < len(self.expert_names)]

    def compute_load_balancing_loss(self, task_type: Optional[str] = None) -> torch.Tensor:

        if self.router is None:
            return torch.tensor(0.0)
        return self.router.compute_load_balancing_loss(task_type)

    def log_statistics(self, logger, phase: str = "TRAIN",
                       task_type: Optional[str] = None):

        if self.router is None:
            logger.info(f"[ResidualBridge] Skipped statistics (use_adapter=False)")
            return
        if task_type is None:
            task_type = self.router.get_active_task()
        if task_type is None:
            return

        stats = self.router.get_activation_stats(task_type)
        total_samples = stats.get('total_samples', torch.tensor(0)).item()

        if total_samples == 0:
            return

        total_decisions = total_samples * self.top_k
        counts = stats.get('activation_counts', torch.zeros(self.num_experts))
        weights = stats.get('accumulated_weights', torch.zeros(self.num_experts))

        logger.info("=" * 60)
        logger.info(f"📊 ResidualBridge Expert Usage ({phase}) - Task: {task_type}")

        if self.gate is not None:
            gate_val = self.get_gate_value()
            logger.info(f"Residual Gate Value: {gate_val:.4f}")

        logger.info(f"{'Expert':<25} | {'Active %':<10} | {'Avg Weight':<10} | {'Frozen'}")
        logger.info("-" * 60)

        for idx, name in enumerate(self.expert_names):
            count = int(counts[idx].item())
            weight_sum = weights[idx].item()
            active_pct = (count / total_decisions) * 100 if total_decisions > 0 else 0
            avg_weight = (weight_sum / count) if count > 0 else 0.0
            frozen_str = "❄️" if name in self.frozen_experts else "🔥"
            logger.info(f"{name:<25} | {active_pct:6.2f}%    | {avg_weight:6.4f}     | {frozen_str}")

        logger.info("=" * 60)
