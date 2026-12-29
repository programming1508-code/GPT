import torch.nn as nn
from torch.nn import functional as F 

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, 128)
        self.linear = nn.Linear(128, vocab_size)

    def forward(self, idx, targets=None):
        x = self.embedding(idx)
        logits = self.linear(x)

        B, T, C = logits.shape
        logits = logits.reshape(B*T, C)

        if targets is not None:
            targets = targets.reshape(B*T)
            loss = F.cross_entropy(logits, targets)
        else:
            loss = None

        return logits, loss