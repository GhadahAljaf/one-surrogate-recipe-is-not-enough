"""Model names, checkpoints and predictions of ensembles.

A checkpoint is called <architecture>_<recipe>_s<seed>.pth. Ensembles and sets of surrogates have short names:
    plain_s2           the plain ensemble of seed 2 (recipes of ensembles: plain, ls, aug, aug_ls, colour)
    mixed_ppa_s2       ResNet-18 and DenseNet-121 of plain_s2 with MobileNetV2 of aug_ls_s2 (p = plain, a = aug_ls)
    single_colour_s1   the ResNet-34 surrogate trained with the recipe "colour", run 1
    trio_adamw_s3      the three surrogates trained with the recipe "adamw", run 3
    pair_sgd_s1        the same without RegNet-Y-400MF
"""
import hashlib
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from data import MEAN, STD

MEMBERS = ("resnet18", "densenet121", "mobilenet_v2")
SURROGATES = ("resnet34", "efficientnet_b0", "regnet_y_400mf")
NUM_CLASSES = {"imagenet100": 100, "food101": 101}
MIXED = {"p": "plain", "a": "aug_ls"}


def checkpoints(name):
    """The checkpoints (without .pth) of an ensemble or a set of surrogates."""
    kind, _, rest = name.partition("_")
    if kind == "single":
        return [f"resnet34_{rest}"]
    if kind == "trio":
        return [f"{arch}_{rest}" for arch in SURROGATES]
    if kind == "pair":
        return [f"{arch}_{rest}" for arch in SURROGATES[:2]]
    if kind == "mixed":
        letters, seed = rest.split("_")
        return [f"{arch}_{MIXED[letter]}_{seed}" for arch, letter in zip(MEMBERS, letters)]
    return [f"{arch}_{name}" for arch in MEMBERS]


class Classifier(nn.Module):
    """A torchvision model that takes images in [0, 1]. Attacks can then work on pixel values."""

    def __init__(self, dataset, checkpoint, model_dir):
        super().__init__()
        arch = next(a for a in MEMBERS + SURROGATES if checkpoint.startswith(a + "_"))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        self.net = torchvision.models.get_model(arch, weights=None, num_classes=NUM_CLASSES[dataset])
        path = os.path.join(model_dir, checkpoint + ".pth")
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def find_checkpoints(names, model_dir):
    """{checkpoint: file} for all checkpoints of the given ensembles and sets of surrogates."""
    files = {c: os.path.join(model_dir, c + ".pth") for name in names for c in checkpoints(name)}
    missing = [c for c, path in files.items() if not os.path.isfile(path)]
    if missing:
        raise SystemExit(f"Not in {model_dir}: " + ", ".join(missing))
    return files


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while part := f.read(1 << 20):
            digest.update(part)
    return digest.hexdigest()


def load_models(names, dataset, model_dir, device):
    """{checkpoint: model} for all checkpoints of the given ensembles and sets of surrogates."""
    return {c: Classifier(dataset, c, model_dir).eval().to(device) for c in find_checkpoints(names, model_dir)}


@torch.no_grad()
def predict(models, ensembles, images, device, batch_size=100):
    """Predicted class of every model and of the soft vote of every ensemble for 8-bit images."""
    probabilities = {}
    for name, model in models.items():
        batches = (images[i:i + batch_size].float().div(255).to(device) for i in range(0, len(images), batch_size))
        probabilities[name] = torch.cat([F.softmax(model(x).float(), 1).cpu() for x in batches])
    votes = {e: sum(probabilities[c] for c in checkpoints(e)) / len(checkpoints(e)) for e in ensembles}
    return {name: p.argmax(1).to(torch.uint8).numpy() for name, p in {**probabilities, **votes}.items()}
