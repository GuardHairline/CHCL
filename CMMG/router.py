import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from typing import Optional, List, Dict, Set

logger = logging.getLogger(__name__)

class TaskAwareRouter(nn.Module):

    TASK_TYPES = ['masc', 'mate', 'mner', 'mabsa']

    TASK_MAPPING = {
        'asc': 'masc',
        'masc': 'masc',
        'ate': 'mate',
        'mate': 'mate',
        'ner': 'mner',
        'mner': 'mner',
        'absa': 'mabsa',
        'mabsa': 'mabsa',
    }

    def __init__(self, input_dim: int, num_experts: int, top_k: int = 3,
                 noise_std: float = 0.1):

        super().__init__()
        self.input_dim = input_dim
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.noise_std = noise_std

        self.current_task_type: Optional[str] = None

        self.use_shared_gate = False

        self.task_gates = nn.ModuleDict({
            task_type: nn.Linear(input_dim, num_experts, bias=False)
            for task_type in self.TASK_TYPES
        })

        self.shared_gate = nn.Linear(input_dim, num_experts, bias=False)

        for gate in self.task_gates.values():
            nn.init.normal_(gate.weight, std=0.02)
        nn.init.normal_(self.shared_gate.weight, std=0.02)

        for task_type in self.TASK_TYPES:
            self.register_buffer(
                f'{task_type}_activation_counts',
                torch.zeros(num_experts)
            )
            self.register_buffer(
                f'{task_type}_accumulated_weights',
                torch.zeros(num_experts)
            )
            self.register_buffer(
                f'{task_type}_total_samples',
                torch.tensor(0)
            )

    def enable_shared_gate(self):

        self.use_shared_gate = True
        logger.info("[TaskAwareRouter] 🔀 ABLATION: Shared gate mode ENABLED")

    @classmethod
    def normalize_task_type(cls, task_name: str) -> str:

        task_name = task_name.lower().strip()
        if task_name in cls.TASK_MAPPING:
            return cls.TASK_MAPPING[task_name]
        raise ValueError(f"Unknown task name: {task_name}. "
                        f"Valid names: {list(cls.TASK_MAPPING.keys())}")

    def set_active_task(self, task_name: str) -> str:

        base_type = self.normalize_task_type(task_name)
        self.current_task_type = base_type

        for name, gate in self.task_gates.items():
            requires_grad = (name == base_type)
            for p in gate.parameters():
                p.requires_grad = requires_grad

        return base_type

    def get_active_task(self) -> Optional[str]:

        return self.current_task_type

    def get_trainable_params(self) -> List[nn.Parameter]:

        if self.current_task_type is None:
            logger.warning("⚠️ [FALLBACK] get_trainable_params: No current task has been set; an empty list is returned.")
            return []
        return list(self.task_gates[self.current_task_type].parameters())

    def reset_stats(self, task_type: Optional[str] = None):

        if task_type is not None:
            base_type = self.normalize_task_type(task_type)
            types_to_reset = [base_type]
        else:
            types_to_reset = self.TASK_TYPES

        for t in types_to_reset:
            getattr(self, f'{t}_activation_counts').zero_()
            getattr(self, f'{t}_accumulated_weights').zero_()
            getattr(self, f'{t}_total_samples').zero_()

    def get_activation_stats(self, task_type: Optional[str] = None) -> Dict[str, torch.Tensor]:

        if task_type is None:
            task_type = self.current_task_type
        if task_type is None:
            logger.warning("⚠️ [FALLBACK] get_activation_stats: No task type specified and no current task has been set; an empty dictionary is returned.")
            return {}

        base_type = self.normalize_task_type(task_type)
        return {
            'activation_counts': getattr(self, f'{base_type}_activation_counts'),
            'accumulated_weights': getattr(self, f'{base_type}_accumulated_weights'),
            'total_samples': getattr(self, f'{base_type}_total_samples'),
        }

    def get_topk_activated_experts(self, k: Optional[int] = None,
                                   task_type: Optional[str] = None) -> List[int]:

        if k is None:
            k = self.top_k
        if task_type is None:
            task_type = self.current_task_type
        if task_type is None:
            return []

        base_type = self.normalize_task_type(task_type)
        counts = getattr(self, f'{base_type}_activation_counts')
        _, indices = counts.topk(min(k, self.num_experts))
        return indices.tolist()

    def forward(self, x: torch.Tensor,
                task_type: Optional[str] = None,
                excluded_experts: Optional[Set[int]] = None) -> tuple:

        if task_type is not None:
            use_task_type = self.normalize_task_type(task_type)
        else:
            use_task_type = self.current_task_type

        if use_task_type is None:
            raise ValueError("Must call set_active_task() first or pass task_type")

        batch_size = x.shape[0]

        if x.dim() == 3:
            x_pool = x[:, 0, :]
        else:
            x_pool = x

        if getattr(self, 'use_shared_gate', False):
            gate = self.shared_gate
        else:
            gate = self.task_gates[use_task_type]
        logits = gate(x_pool)

        if excluded_experts and len(excluded_experts) > 0:
            mask = torch.zeros(self.num_experts, device=logits.device, dtype=torch.bool)
            for idx in excluded_experts:
                if 0 <= idx < self.num_experts:
                    mask[idx] = True
            logits = logits.masked_fill(mask.unsqueeze(0), float('-inf'))

        if self.training and self.noise_std > 0:
            noise = torch.randn_like(logits) * self.noise_std
            logits = logits + noise

        topk_logits, topk_indices = logits.topk(self.top_k, dim=-1)
        topk_weights = F.softmax(topk_logits, dim=-1)

        if self.training:
            with torch.no_grad():
                counts = getattr(self, f'{use_task_type}_activation_counts')
                weights_attr = getattr(self, f'{use_task_type}_accumulated_weights')
                total = getattr(self, f'{use_task_type}_total_samples')

                total.add_(batch_size)
                flat_indices = topk_indices.flatten()
                flat_weights = topk_weights.flatten()
                ones = torch.ones_like(flat_indices, dtype=torch.float)
                counts.scatter_add_(0, flat_indices, ones)
                weights_attr.scatter_add_(0, flat_indices, flat_weights)

        return topk_indices, topk_weights

    def compute_load_balancing_loss(self, task_type: Optional[str] = None) -> torch.Tensor:

        if task_type is None:
            task_type = self.current_task_type
        if task_type is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)

        base_type = self.normalize_task_type(task_type)
        total = getattr(self, f'{base_type}_total_samples')

        if total == 0:
            return torch.tensor(0.0, device=next(self.parameters()).device)

        counts = getattr(self, f'{base_type}_activation_counts')
        avg_usage = counts / (total * self.top_k + 1e-10)

        cv_squared = avg_usage.var() / (avg_usage.mean() ** 2 + 1e-10)

        return cv_squared

    def log_statistics(self, logger, phase: str = "TRAIN",
                       task_type: Optional[str] = None):

        if task_type is None:
            task_type = self.current_task_type
        if task_type is None:
            return

        base_type = self.normalize_task_type(task_type)
        total = getattr(self, f'{base_type}_total_samples').item()

        if total == 0:
            return

        counts = getattr(self, f'{base_type}_activation_counts')
        weights = getattr(self, f'{base_type}_accumulated_weights')
        total_decisions = total * self.top_k

        logger.info("=" * 60)
        logger.info(f"📊 TaskAwareRouter Expert Usage ({phase}) - Task: {base_type}")
        logger.info(f"{'Expert':<10} | {'Active %':<10} | {'Avg Weight':<10}")
        logger.info("-" * 60)

        for idx in range(self.num_experts):
            count = int(counts[idx].item())
            weight_sum = weights[idx].item()
            active_pct = (count / total_decisions) * 100 if total_decisions > 0 else 0
            avg_weight = (weight_sum / count) if count > 0 else 0.0
            logger.info(f"E{idx:<9} | {active_pct:6.2f}%    | {avg_weight:6.4f}")

        logger.info("=" * 60)
