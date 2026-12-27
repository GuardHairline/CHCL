import torch
import torch.nn as nn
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
