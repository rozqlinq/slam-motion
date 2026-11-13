# four models with same backbone, different head. (B, T, 3, H, W) -> (B, 7)

import torch
from torch import nn


class ClipModel(nn.Module): # base class, keeps the backbone and turns clip into frame features
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape[0], x.shape[1] 
        # put all frames in one big batch so resnet runs only once
        x = x.reshape(B * T, 3, x.shape[3], x.shape[4])  # (B*T, 3, H, W)
        feats = self.backbone(x)  # (B*T, 512)
        feats = feats.reshape(B, T, -1)  # back to (B, T, 512)
        return feats


class SingleFrameModel(ClipModel):
    # sees only middle frame -> no motion info
    def __init__(self, backbone, num_classes: int = 7, dropout: float = 0.3):
        super().__init__(backbone)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[1] == 1, "single frame model needs T = 1"
        feats = self.encode(x)  # (B, 1, 512)
        f = feats[:, 0]  # (B, 512)
        return self.fc(self.dropout(f))  # (B, 7)


class MeanPoolModel(ClipModel):
    # sees all frames and averages them -> order doesn't matter
    def __init__(self, backbone, num_classes: int = 7, dropout: float = 0.3):
        super().__init__(backbone)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encode(x)  # (B, T, 512)
        avg = feats.mean(dim=1)  # (B, 512)
        return self.fc(self.dropout(avg))  # (B, 7)


class GRUModel(ClipModel):
    # reads frame features in order -> can use temporal info
    # with shuffle_train = true -> same GRU, but every clip gets random frame order
    def __init__(self, backbone, num_classes: int = 7, hidden: int = 256,
                 dropout: float = 0.3, shuffle_train: bool = False):
        super().__init__(backbone)
        self.shuffle_train = shuffle_train
        # unidirectional -> reversed order probe makes sense
        self.gru = nn.GRU(512, hidden, num_layers=1, batch_first=True, bidirectional=False)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encode(x)  # (B, T, 512)

        if self.training and self.shuffle_train:
            # same as shuffling frames, since resnet encodes each frame separately
            B, T, D = feats.shape
            perm = torch.argsort(torch.rand(B, T, device=feats.device), dim=1)  # random order per clip; (B, T)
            idx = perm.unsqueeze(2).expand(B, T, D)  # same shape as feats
            feats = torch.gather(feats, 1, idx)

        _, h_n = self.gru(feats)  # h_n: (1, B, 256)
        last = h_n[-1]  # state after last frame -> (B, 256)
        return self.fc(self.dropout(last))  # (B, 7)