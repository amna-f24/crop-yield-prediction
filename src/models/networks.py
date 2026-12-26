"""Phase 6: CNN only, LSTM only and CNN-LSTM. Patch embeddings are averaged per district-season."""
import torch
from torch import nn


class YieldNet(nn.Module):
    def __init__(self, use_cnn, use_lstm, hidden=32, dropout=0.3):
        super().__init__()
        self.cnn = self.lstm = None
        if use_cnn:
            layers, c_in = [], 16
            for c in (16, 32, hidden):
                layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.GroupNorm(4, c), nn.ReLU(), nn.MaxPool2d(2)]
                c_in = c
            self.cnn = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        if use_lstm:
            self.lstm = nn.LSTM(16, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * (use_cnn + use_lstm), hidden),
                                  nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, seq=None, img=None, present=None):
        parts = []
        if self.cnn is not None:
            b, k = img.shape[:2]
            e = self.cnn(img.flatten(0, 1)).view(b, k, -1)
            parts.append((e * present[..., None]).sum(1) / present.sum(1, keepdim=True).clamp(min=1))
        if self.lstm is not None:
            parts.append(self.lstm(seq)[1][0][-1])
        return self.head(torch.cat(parts, 1)).squeeze(1)
