import torch
import torch.nn as nn
import logging
from typing import Optional, List, Set, Dict

from .expert import LoRAExpert
from .router import TaskAwareRouter

logger = logging.getLogger(__name__)

_forward_call_count = 0

class MoEAdapter(nn.Module):

    def __init__(self, hidden_size: int, expert_config: dict, top_k: int = 4,
                 noise_std: float = 0.1):

        super().__init__()
        self.hidden_size = hidden_size
        self.expert_names = list(expert_config.keys())
        self.num_experts = len(self.expert_names)
        self.top_k = min(top_k, self.num_experts)

        self.experts = nn.ModuleDict({
            name: LoRAExpert(hidden_size, r=expert_config[name].get('r', 8))
            for name in self.expert_names
        })

        self.router = TaskAwareRouter(
            hidden_size,
            self.num_experts,
            top_k=self.top_k,
            noise_std=noise_std
        )

        self.frozen_experts: Set[str] = set()

        self.task_frozen_experts: Dict[str, Set[str]] = {}

        self.allow_forward_transfer = True

    def set_active_task(self, task_name: str) -> str:

        return self.router.set_active_task(task_name)

    def get_active_task(self) -> Optional[str]:

        return self.router.get_active_task()

    def freeze_expert(self, expert_name: str):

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

        indices = self.router.get_topk_activated_experts(k, task_type)
        for idx in indices:
            if idx < len(self.expert_names):
                self.freeze_expert(self.expert_names[idx])

    def get_frozen_experts(self) -> List[str]:

        return list(self.frozen_experts)

    def mark_task_frozen_experts(self, task_type: str, expert_names: List[str]):

        normalized_task = TaskAwareRouter.normalize_task_type(task_type)
        if normalized_task not in self.task_frozen_experts:
            self.task_frozen_experts[normalized_task] = set()
        self.task_frozen_experts[normalized_task].update(expert_names)

    def get_other_tasks_frozen_experts(self, current_task: str) -> Set[str]:

        normalized_current = TaskAwareRouter.normalize_task_type(current_task)
        other_frozen = set()
        for task_type, experts in self.task_frozen_experts.items():
            if task_type != normalized_current:
                other_frozen.update(experts)
        return other_frozen

    def get_trainable_params(self) -> List[nn.Parameter]:

        params = []

        params.extend(self.router.get_trainable_params())

        for name, expert in self.experts.items():
            if name not in self.frozen_experts:
                params.extend(expert.parameters())

        return params

    def reset_stats(self, task_type: Optional[str] = None):

        self.router.reset_stats(task_type)

    def forward(self, hidden_states: torch.Tensor,
                task_type: Optional[str] = None) -> torch.Tensor:

        global _forward_call_count
        _forward_call_count += 1

        if _forward_call_count % 1000 == 1:
            logger.info(f"[MoEAdapter.forward] call #{_forward_call_count}, training={self.training}, active_task={self.router.current_task_type}")

        batch_size = hidden_states.shape[0]

        excluded_experts = None
        current_task = task_type or self.router.current_task_type

        if self.allow_forward_transfer:
            if _forward_call_count % 10000 == 1:
                frozen_count = len(self.frozen_experts)
                logger.info(f"[MoEAdapter.forward] FORWARD_TRANSFER mode: "
                           f"task={current_task}, frozen={frozen_count}")

        elif self.training:

            if current_task:
                other_frozen = self.get_other_tasks_frozen_experts(current_task)
                if other_frozen:
                    excluded_experts = set()
                    for name in other_frozen:
                        try:
                            idx = self.expert_names.index(name)
                            excluded_experts.add(idx)
                        except ValueError:
                            pass
                    if _forward_call_count % 1000 == 1:
                        logger.info(f"[MoEAdapter.forward] TRAIN: Excluding {len(excluded_experts)} experts from other tasks")
        else:

            from .router import TaskAwareRouter
            normalized_task = TaskAwareRouter.normalize_task_type(current_task) if current_task else None

            should_log = (_forward_call_count == 1) or (_forward_call_count % 10000 == 1)

            if normalized_task and normalized_task in self.task_frozen_experts:

                task_frozen = self.task_frozen_experts[normalized_task]
                if task_frozen:

                    excluded_experts = set()
                    for idx, name in enumerate(self.expert_names):
                        if name not in task_frozen:
                            excluded_experts.add(idx)
                    if should_log:
                        logger.info(f"EVAL (History task '{normalized_task}'): "
                                   f"Reuse {len(task_frozen)} frozen experts, Exclude {len(excluded_experts)} experts")
            else:

                if should_log:
                    frozen_tasks = list(self.task_frozen_experts.keys()) if self.task_frozen_experts else []
                    logger.info(f" EVAL (task '{normalized_task}'): "
                               f"Router | Frozen tasks={frozen_tasks}")

        indices, weights = self.router(hidden_states, task_type, excluded_experts)

        final_output = torch.zeros_like(hidden_states)

        for expert_idx, name in enumerate(self.expert_names):
            mask = (indices == expert_idx)

            if mask.any():
                expert_out = self.experts[name](hidden_states)
                sample_weight = (weights * mask.float()).sum(dim=1).view(batch_size, 1, 1)
                final_output = final_output + sample_weight * expert_out

        return final_output

    def compute_load_balancing_loss(self, task_type: Optional[str] = None) -> torch.Tensor:

        return self.router.compute_load_balancing_loss(task_type)

    def log_statistics(self, logger, phase: str = "TRAIN",
                       task_type: Optional[str] = None):

        self.router.log_statistics(logger, phase, task_type)

        if self.frozen_experts:
            logger.info(f"❄️ Frozen Experts: {', '.join(sorted(self.frozen_experts))}")
