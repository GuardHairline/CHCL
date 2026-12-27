import torch
import torch.nn as nn

class MASCHead(nn.Module):
    def __init__(self, input_dim, num_labels, dropout_prob=0.1, hidden_dim=None):

        super().__init__()
        if hidden_dim is None:
            hidden_dim = input_dim

        self.shared_layer = nn.Sequential(
            nn.Dropout(dropout_prob),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_prob)
        )

        self.classifier = nn.Linear(input_dim, num_labels)

    def forward(self, cls_features, labels=None, mask=None, **kwargs):
        shared_out = self.shared_layer(cls_features)
        logits = self.classifier(shared_out)
        return logits
