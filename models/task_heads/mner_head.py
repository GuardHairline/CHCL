import torch
import torch.nn as nn
from torchcrf import CRF
class MNERHead(nn.Module):

    def __init__(self, input_dim, num_labels, dropout_prob=0.3, hidden_dim=None, use_crf=True):
        super().__init__()
        self.input_dim = input_dim
        self.num_labels = num_labels
        self.use_crf = use_crf

        self.dropout = nn.Dropout(dropout_prob)

        self.classifier = nn.Linear(input_dim, num_labels)

        if use_crf:
            self.crf = CRF(num_labels, batch_first=True)
        else:
            self.crf = None

    def forward(self, features, labels=None, mask=None):
        x = self.dropout(features)
        logits = self.classifier(x)

        if labels is not None:
            if self.use_crf:
                return self._compute_crf_loss(logits, labels, mask)
            else:
                return self._compute_ce_loss(logits, labels, mask)
        else:
            return logits

    def _compute_crf_loss(self, logits, labels, mask):
        if mask is None:
            mask = torch.ones(logits.size()[:2], dtype=torch.bool, device=logits.device)
        else:
            mask = mask.bool()

        crf_labels = labels.clone()
        crf_labels[crf_labels == -100] = 0

        log_likelihood = self.crf(logits, crf_labels, mask=mask, reduction='mean')
        return -log_likelihood, logits

    def _compute_ce_loss(self, logits, labels, mask):
        loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
        loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
        return loss, logits
    def decode(self, features, mask=None):
            logits = self.forward(features, mask=mask, labels=None)
            if self.use_crf:
                if mask is None:
                    mask = torch.ones(logits.size()[:2], dtype=torch.bool, device=logits.device)
                else:
                    mask = mask.bool()
                preds_list = self.crf.decode(logits, mask=mask)

                bsz, seq_len, _ = logits.size()
                preds = torch.full((bsz, seq_len), -100, dtype=torch.long, device=logits.device)
                for i, p in enumerate(preds_list):
                    preds[i, :len(p)] = torch.tensor(p, device=logits.device)
                return preds
            else:
                return torch.argmax(logits, dim=-1)
