# ResNet-18 backbone shared by all models: (N, 3, H, W) -> (N, 512)

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class ResNet18Backbone(nn.Module):
    def __init__(self, pretrained: bool = True, freeze: bool = False):
        super().__init__()
        self.net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.net.fc = nn.Identity()  # drop imagenet classifier, keep 512-d feature
        self.out_dim = 512
        self.freeze = freeze
        
        if freeze:
            for p in self.net.parameters():
                p.requires_grad = False
            self.train()

    def train(self, mode: bool = True):
        # when backbone is frozen BatchNorm should keep using imagenet stats and not update them -> keep it in eval
        return super().train(mode and not self.freeze)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 3, H, W) -> (N, 512)
        return self.net(x)
