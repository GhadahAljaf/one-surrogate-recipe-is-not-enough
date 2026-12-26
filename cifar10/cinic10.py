"""The 50,000 CINIC-10 images used to train surrogates that do not see CIFAR-10 images.

CINIC-10 (Darlow et al., 2018) consists of CIFAR-10 images and of ImageNet images resized to 32x32. Only the ImageNet
part of its training split is used: 5,000 images per class, drawn with a fixed seed.
"""
import os
import re

import numpy as np

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]    # as in CIFAR-10
PER_CLASS = 5000
SEED = 20261116
IMAGENET_NAME = re.compile(r"^n\d+_\d+\.png$")              # images from CIFAR-10 are called cifar10-*.png


def select_images(cinic_root):
    """The selected file names for each class."""
    train = os.path.join(cinic_root, "train")
    found = sorted(d for d in os.listdir(train) if not d.startswith("."))
    if found != sorted(CLASSES):
        raise SystemExit(f"{train} does not contain the ten CIFAR-10 classes")
    rng = np.random.default_rng(SEED)
    selection = {}
    for c in CLASSES:
        names = [n for n in sorted(os.listdir(os.path.join(train, c))) if IMAGENET_NAME.match(n)]
        if len(names) < PER_CLASS:
            raise SystemExit(f"Class {c} has only {len(names)} ImageNet images")
        selection[c] = sorted(names[i] for i in rng.permutation(len(names))[:PER_CLASS])
    return selection


def load_images(cinic_root, cache=None):
    """The selected images (50,000 x 32 x 32 x 3, uint8) and their labels. The arrays are stored in the file `cache`,
    if one is given, because reading the image files takes several minutes."""
    if cache and os.path.isfile(cache):
        with np.load(cache) as z:
            return z["images"], z["labels"]
    from PIL import Image
    images, labels = [], []
    for label, (c, names) in enumerate(select_images(cinic_root).items()):
        for name in names:
            with Image.open(os.path.join(cinic_root, "train", c, name)) as image:
                images.append(np.asarray(image.convert("RGB"), dtype=np.uint8))
            labels.append(label)
    images, labels = np.stack(images), np.array(labels, dtype=np.int64)
    if cache:
        os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
        temporary = f"{cache}.{os.getpid()}.tmp.npz"        # several trainings may start at the same time
        np.savez(temporary, images=images, labels=labels)
        os.replace(temporary, cache)
    return images, labels
