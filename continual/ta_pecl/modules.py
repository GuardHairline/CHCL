import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class LoRAExpert(nn.Module):

    def __init__(self, input_dim, r=8, alpha=16, dropout=0.1):
        super().__init__()
        self.lora_A = nn.Linear(input_dim, r, bias=False)
        self.lora_B = nn.Linear(r, input_dim, bias=False)
        self.scaling = alpha / r
        self.dropout = nn.Dropout(p=dropout)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return self.lora_B(self.lora_A(self.dropout(x))) * self.scaling

class PureDynamicRouter(nn.Module):

    def __init__(self, input_dim, num_experts, top_k=4, noise_std=0.1):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.noise_std = noise_std

        self.gate = nn.Linear(input_dim, num_experts, bias=False)
        nn.init.normal_(self.gate.weight, std=0.02)

        self.register_buffer('activation_counts', torch.zeros(num_experts))
        self.register_buffer('accumulated_weights', torch.zeros(num_experts))
        self.register_buffer('total_samples', torch.tensor(0))

    def reset_stats(self):
        self.activation_counts.zero_()
        self.accumulated_weights.zero_()
        self.total_samples.zero_()

    def get_topk_activated_experts(self, k=None):

        if k is None:
            k = self.top_k
        _, indices = self.activation_counts.topk(min(k, self.num_experts))
        return indices.tolist()

    def forward(self, x):

        batch_size = x.shape[0]

        if x.dim() == 3:
            x_pool = x[:, 0, :]
        else:
            x_pool = x

        logits = self.gate(x_pool)

        if self.training and self.noise_std > 0:
            noise = torch.randn_like(logits) * self.noise_std
            logits = logits + noise

        topk_logits, topk_indices = logits.topk(self.top_k, dim=-1)
        topk_weights = F.softmax(topk_logits, dim=-1)

        with torch.no_grad():
            self.total_samples += batch_size
            flat_indices = topk_indices.flatten()
            flat_weights = topk_weights.flatten()
            ones = torch.ones_like(flat_indices, dtype=torch.float)
            self.activation_counts.scatter_add_(0, flat_indices, ones)
            self.accumulated_weights.scatter_add_(0, flat_indices, flat_weights)

        return topk_indices, topk_weights

    def compute_load_balancing_loss(self, logits=None):

        if self.total_samples == 0:
            return torch.tensor(0.0, device=self.gate.weight.device)

        avg_usage = self.activation_counts / (self.total_samples * self.top_k + 1e-10)

        cv_squared = avg_usage.var() / (avg_usage.mean() ** 2 + 1e-10)

        return cv_squared

class cmmg_Block(nn.Module):

    def __init__(self, hidden_size, expert_config, top_k=4):
        super().__init__()
        self.expert_names = list(expert_config.keys())
        self.num_experts = len(self.expert_names)
        self.top_k = min(top_k, self.num_experts)

        self.experts = nn.ModuleDict({
            name: LoRAExpert(hidden_size, r=expert_config[name].get('r', 8))
            for name in self.expert_names
        })

        self.router = PureDynamicRouter(
            hidden_size,
            self.num_experts,
            top_k=self.top_k
        )

        self.frozen_experts = set()

    def freeze_expert(self, expert_name):

        if expert_name in self.experts:
            for p in self.experts[expert_name].parameters():
                p.requires_grad = False
            self.frozen_experts.add(expert_name)

    def unfreeze_expert(self, expert_name):

        if expert_name in self.experts:
            for p in self.experts[expert_name].parameters():
                p.requires_grad = True
            self.frozen_experts.discard(expert_name)

    def get_frozen_experts(self):

        return list(self.frozen_experts)

    def forward(self, hidden_states):

        batch_size = hidden_states.shape[0]

        indices, weights = self.router(hidden_states)

        final_output = torch.zeros_like(hidden_states)

        for expert_idx, name in enumerate(self.expert_names):
            mask = (indices == expert_idx)

            if mask.any():
                expert_out = self.experts[name](hidden_states)
                sample_weight = (weights * mask.float()).sum(dim=1).view(batch_size, 1, 1)
                final_output += sample_weight * expert_out

        return final_output
