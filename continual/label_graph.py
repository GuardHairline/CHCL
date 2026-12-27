import torch
import torch.nn as nn
import torch.nn.functional as F

class LabelGraph(nn.Module):

    def __init__(self, label_emb, tau=0.5):
        super().__init__()
        self.tau = tau
        with torch.no_grad():
            z = label_emb.embedding.weight
            sim = F.cosine_similarity(z.unsqueeze(1), z.unsqueeze(0), dim=-1)
            sim.fill_diagonal_(0)
            self.register_buffer('G', sim)

    def forward(self, task_name, logits):
        prob = logits.softmax(-1)
        smoothed = (1-self.tau) * prob + self.tau * (prob @ self.G)
        self.consistency_loss = F.kl_div(
            smoothed.log(), prob.detach(), reduction='batchmean')
        new_logits = smoothed.log()
        return new_logits
