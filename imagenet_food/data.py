"""Image lists, transforms and evaluation images of ImageNet-100 and Food-101.

The data folder (--data_dir) is, for ImageNet-100, the folder with train/<class>/ and val/<class>/ of ILSVRC-2012 and,
for Food-101, the folder food-101 with images/ and meta/. The training images of every model are listed in
splits/<dataset>/ (see make_splits.py).
"""
import gzip
import json
import os

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SPLITS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "splits")
TRAINING_FOLDER = {"imagenet100": "train", "food101": "images"}
EVALUATION_FOLDER = {"imagenet100": "val", "food101": "images"}
CENTRE_CROP = [T.Resize(256), T.CenterCrop(224)]
IMAGES_PER_CLASS = 50                                       # for the evaluation


class ImageList(Dataset):
    """Images given by names that start with their class folder, such as n01440764/n01440764_10026.JPEG."""

    def __init__(self, folder, names, classes, transform):
        index = {c: i for i, c in enumerate(classes)}
        self.paths = [os.path.join(folder, name) for name in names]
        self.labels = [index[name.split("/")[0]] for name in names]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with open(self.paths[i], "rb") as f:
            image = Image.open(f).convert("RGB")
        return self.transform(image), self.labels[i]


def read_classes(dataset):
    with open(os.path.join(SPLITS, dataset, "classes.txt")) as f:
        return f.read().split()


def training_images(dataset, data_dir, part, transform):
    """The training images of one part, for example `resnet18` for this ensemble member or `surrogates`."""
    path = os.path.join(SPLITS, dataset, f"{part}.txt.gz")
    if not os.path.isfile(path):
        raise SystemExit(f"{path} not found; make_splits.py writes the lists")
    with gzip.open(path, "rt") as f:
        names = f.read().split()
    return ImageList(os.path.join(data_dir, TRAINING_FOLDER[dataset]), names, read_classes(dataset), transform)


def evaluation_images(dataset, data_dir, transform):
    """All validation images of the 100 ImageNet classes or all test images of Food-101, sorted by class and name."""
    classes = read_classes(dataset)
    folder = os.path.join(data_dir, EVALUATION_FOLDER[dataset])
    if dataset == "imagenet100":
        names = [f"{c}/{name}" for c in classes for name in sorted(os.listdir(os.path.join(folder, c)))]
    else:
        with open(os.path.join(data_dir, "meta", "test.json")) as f:
            test = json.load(f)
        names = [f"{name}.jpg" for c in classes for name in sorted(test[c])]
    return ImageList(folder, names, classes, transform)


def balanced_indices(labels):
    """The 50 evaluation images per class, ordered so that consecutive images cover all classes in turn."""
    rng = np.random.default_rng(0)
    labels = np.asarray(labels)
    chosen = []
    for c in np.unique(labels):
        images = np.flatnonzero(labels == c)
        chosen.append(images[rng.permutation(len(images))[:IMAGES_PER_CLASS]])
    return np.stack(chosen, axis=1).reshape(-1)


def random_indices(total, size, seed):
    """A random subset for the measurements that do not use the class-balanced images."""
    return torch.randperm(total, generator=torch.Generator().manual_seed(seed))[:size].numpy()


def load_images(dataset, data_dir, indices=None, workers=2):
    """Centre crops of evaluation images as 8-bit tensors, their labels and their indices (default: balanced)."""
    images = evaluation_images(dataset, data_dir, T.Compose([*CENTRE_CROP, T.PILToTensor()]))
    if indices is None:
        indices = balanced_indices(images.labels)
    x, y = zip(*DataLoader(Subset(images, indices.tolist()), batch_size=100, num_workers=workers))
    return torch.cat(x), torch.cat(y), indices
