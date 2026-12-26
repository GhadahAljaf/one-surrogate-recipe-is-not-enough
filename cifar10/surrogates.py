"""CIFAR-10 surrogates: the three architectures come from the model definitions of the released code."""
import sys

import torch
import torch.nn as nn

MEAN, STD = (0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)              # as in the released code
SURROGATES = {"resnet34": "ResNet34", "efficientnet_b0": "EfficientNetB0", "regnet_y_400mf": "RegNetY_400MF"}


def build_surrogate(repo, arch):
    """A new network. `repo` is the clone of the released code."""
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from models import cifar10_models
    return getattr(cifar10_models, SURROGATES[arch])()


class Surrogate(nn.Module):
    """A trained surrogate that normalises its input itself, so that attacks work on pixel values in [0, 1]."""

    def __init__(self, repo, arch, checkpoint):
        super().__init__()
        self.net = build_surrogate(repo, arch)
        self.net.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)
