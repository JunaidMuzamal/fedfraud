"""CNN-LSTM backbone used by every federated strategy (paper Sec. 4.3)."""
import numpy as np
import torch
import torch.nn as nn


class CNNLSTM(nn.Module):
    """Treats the d standardised features as a length-d sequence with one channel.

    Conv1d(1->32,k=3) -> ReLU -> Conv1d(32->64,k=3) -> ReLU -> MaxPool(2) -> LSTM(64->H) -> Dropout -> Linear(H->1)
    """

    def __init__(self, n_features: int, hidden: int = 64, dropout: float = 0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, 3, padding=1), nn.ReLU(),
            nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool1d(2, ceil_mode=True),
        )
        self.lstm = nn.LSTM(64, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.conv(x.unsqueeze(1))          # (B,64,d)
        out, _ = self.lstm(h.transpose(1, 2))  # (B,d,H)
        return self.fc(self.drop(out[:, -1])).squeeze(-1)


def get_flat(model) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def set_flat(model, flat: torch.Tensor):
    i = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(flat[i:i + n].view_as(p))
        i += n


@torch.no_grad()
def predict_proba(model, X: np.ndarray, bs: int = 8192) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + bs]))).numpy())
    return np.concatenate(out)


@torch.no_grad()
def bce_loss(model, X, y, bs: int = 8192) -> float:
    model.eval()
    tot, n = 0.0, 0
    f = nn.BCEWithLogitsLoss(reduction="sum")
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs]); yb = torch.from_numpy(y[i:i + bs]).float()
        tot += f(model(xb), yb).item(); n += len(xb)
    return tot / max(n, 1)
