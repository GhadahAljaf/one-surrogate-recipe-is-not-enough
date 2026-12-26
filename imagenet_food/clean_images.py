"""Measurements on the clean evaluation images for every checkpoint in a folder.

    python imagenet_food/clean_images.py --dataset imagenet100 --data_dir data/imagenet \
        --model_dir checkpoints/imagenet100 --ensembles plain_s2 aug_s2 colour_s2 --out results/imagenet100_clean.npz

The output file has labels and images as in run_attacks.py and, for every checkpoint,
    clean|<checkpoint>        predicted class of every image
    greyscale|<checkpoint>    predicted class of the greyscale version of every image
    gradient|<checkpoint>     colour share of the loss gradient for the first ten images per class
The predictions are also given for the soft vote of the ensembles named on the command line.
"""
import argparse
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F

import data
from attacks import colour_share
from models import NUM_CLASSES, Classifier, checkpoints, load_models, predict

GRADIENT_IMAGES = 10            # per class


def to_greyscale(images):
    """8-bit greyscale versions with the usual weights of red, green and blue, repeated in all three channels."""
    weights = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    grey = [torch.round((x.float() * weights).sum(1, keepdim=True)).to(torch.uint8) for x in images.split(500)]
    return torch.cat(grey).expand(-1, 3, -1, -1)


def gradient_colour_share(model, images, labels, device, batch_size=20):
    """Colour share of the input gradient of the cross-entropy loss, for every image."""
    shares = []
    for i in range(0, len(images), batch_size):
        x = images[i:i + batch_size].float().div(255).to(device).requires_grad_(True)
        loss = F.cross_entropy(model(x), labels[i:i + batch_size].to(device), reduction="sum")
        shares.append(colour_share(torch.autograd.grad(loss, x)[0]).cpu())
    return torch.cat(shares).numpy()


def main():
    parser = argparse.ArgumentParser(description="Measurements on the clean images for every checkpoint in a folder.")
    parser.add_argument("--dataset", required=True, choices=sorted(NUM_CLASSES))
    parser.add_argument("--data_dir", required=True, help="see data.py")
    parser.add_argument("--model_dir", required=True, help="folder with the checkpoints of train.py")
    parser.add_argument("--ensembles", nargs="*", default=[], help="names as in models.py")
    parser.add_argument("--out", required=True, help="output file (.npz)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    images, labels, indices = data.load_images(args.dataset, args.data_dir)
    versions = {"clean": images, "greyscale": to_greyscale(images)}
    output = {"labels": labels.numpy().astype(np.uint8), "images": indices.astype(np.int32)}

    def add_predictions(models, ensembles):
        for version, x in versions.items():
            output.update({f"{version}|{name}": p for name, p in predict(models, ensembles, x, device).items()})

    def add_gradient(name, model):
        n = GRADIENT_IMAGES * NUM_CLASSES[args.dataset]
        output[f"gradient|{name}"] = gradient_colour_share(model, images[:n], labels[:n], device)

    for ensemble in args.ensembles:
        members = load_models([ensemble], args.dataset, args.model_dir, device)
        add_predictions(members, [ensemble])
        for name, model in members.items():
            add_gradient(name, model)
    done = {c for e in args.ensembles for c in checkpoints(e)}
    for path in sorted(glob.glob(os.path.join(args.model_dir, "*.pth"))):
        name = os.path.basename(path).removesuffix(".pth")
        if name not in done:
            model = Classifier(args.dataset, name, args.model_dir).eval().to(device)
            add_predictions({name: model}, [])
            add_gradient(name, model)
    np.savez_compressed(args.out, **output)

    print(f"{'':<34}{'clean (%)':>10}{'greyscale (%)':>15}{'colour share of the gradient (%)':>34}")
    for key in [k for k in output if k.startswith("clean|")]:
        name = key.split("|")[1]
        clean, grey = (100 * (output[f"{v}|{name}"] == output["labels"]).mean() for v in versions)
        gradient = output.get(f"gradient|{name}")
        share = "" if gradient is None else f"{100 * gradient.mean():>34.1f}"
        print(f"{name:<34}{clean:>10.2f}{grey:>15.2f}{share}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
