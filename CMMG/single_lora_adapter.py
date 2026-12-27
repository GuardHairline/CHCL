import torch
import torch.nn as nn
import logging
from typing import Optional, List, Set, Dict

from .expert import LoRAExpert

logger = logging.getLogger(__name__)

class DummyRouter:

    def reset_stats(self):
        pass
    def get_stats(self):
        return {}

class SingleLoRAAdapter(nn.Module):

    def __init__(self, hidden_size: int, lora_r: int = 8):

        super().__init__()
        self.hidden_size = hidden_size
        self.lora_r = lora_r

        self.lora = LoRAExpert(hidden_size, r=lora_r)

        self.expert_names = ["lora_0"]
        self.num_experts = 1
        self.top_k = 1

        self.frozen_experts: Set[str] = set()
        self.task_frozen_experts: Dict[str, Set[str]] = {}
        self.current_task_type: Optional[str] = None

        self.router = DummyRouter()

        logger.info(f"[SingleLoRAAdapter] Initialized with hidden_size={hidden_size}, lora_r={lora_r}")

    def set_active_task(self, task_name: str) -> str:

        self.current_task_type = task_name.lower()
        return self.current_task_type

    def get_trainable_params(self) -> List[nn.Parameter]:

        return list(self.lora.parameters())

    def freeze_expert(self, expert_name: str):

        logger.info(f"[SingleLoRAAdapter] freeze_expert called but ignored (ablation mode)")
        pass

    def unfreeze_expert(self, expert_name: str):

        pass

    def mark_task_frozen_experts(self, task_name: str, expert_names: List[str]):

        pass

    def get_frozen_experts(self) -> List[str]:

        return []

    def reset_stats(self, task_type: Optional[str] = None):

        pass

    def forward(self, hidden_states: torch.Tensor,
                task_type: Optional[str] = None) -> torch.Tensor:

        adapter_output = self.lora(hidden_states)

        output = hidden_states + adapter_output

        return output

    def compute_load_balancing_loss(self) -> torch.Tensor:

        return torch.tensor(0.0)

    def get_expert_activation_stats(self) -> Dict[str, float]:

        return {"lora_0": 1.0}
