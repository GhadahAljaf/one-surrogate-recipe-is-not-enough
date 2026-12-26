"""Training recipes of the surrogates and the ensemble members."""
from dataclasses import dataclass

import torch
import torchvision.transforms as T

from data import MEAN, STD

DEFAULT_CROP, NARROW_CROP = (0.08, 1.0), (0.35, 1.0)        # share of the image area that a random crop keeps
MIXUP_ALPHA = 0.2


@dataclass(frozen=True)
class Recipe:
    optimizer: str = "sgd"
    crop: tuple = DEFAULT_CROP
    colour: bool = False                # colour jitter and random greyscale
    trivialaugment: bool = False
    label_smoothing: float = 0.0
    mixup: str = ""                     # "both": weighted labels of both images, "one": only the label with more weight


RECIPES = {
    "sgd": Recipe(),
    "adamw": Recipe(optimizer="adamw", crop=NARROW_CROP, colour=True, label_smoothing=0.1),
    "trivialaugment": Recipe(trivialaugment=True),
    # changes to the SGD recipe
    "adamw_optimizer": Recipe(optimizer="adamw"),
    "ls": Recipe(label_smoothing=0.1),
    "mixup": Recipe(mixup="both"),
    "mixup_one_label": Recipe(mixup="one"),
    "crop": Recipe(crop=NARROW_CROP),
    "colour": Recipe(colour=True),
    "aug": Recipe(crop=NARROW_CROP, colour=True),            # the modified augmentation
    "aug_ls": Recipe(crop=NARROW_CROP, colour=True, label_smoothing=0.1),
}
RECIPES["plain"] = RECIPES["sgd"]                            # its name for ensemble members


def training_transform(recipe):
    steps = [T.RandomResizedCrop(224, scale=recipe.crop), T.RandomHorizontalFlip()]
    if recipe.colour:
        steps += [T.ColorJitter(0.4, 0.4, 0.4, 0.1), T.RandomGrayscale(p=0.1)]
    if recipe.trivialaugment:
        steps.append(T.TrivialAugmentWide(interpolation=T.InterpolationMode.BILINEAR))
    return T.Compose(steps + [T.ToTensor(), T.Normalize(MEAN, STD)])


def build_optimizer(recipe, parameters, epochs):
    if recipe.optimizer == "sgd":
        optimizer = torch.optim.SGD(parameters, lr=0.1, momentum=0.9, weight_decay=1e-4)
        return optimizer, torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    optimizer = torch.optim.AdamW(parameters, lr=1e-3, weight_decay=0.05)
    return optimizer, torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[int(epochs * 0.5), int(epochs * 0.75)], gamma=0.1)
