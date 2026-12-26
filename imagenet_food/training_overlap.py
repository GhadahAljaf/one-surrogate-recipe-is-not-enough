"""Do surrogates that were trained on images of the ensemble members attack better? (ImageNet-100)

    python imagenet_food/training_overlap.py --data_dir data/imagenet --model_dir checkpoints/imagenet100 \
        --out results/imagenet100_overlap.json

Compares surrogates trained on images that no member uses (0% overlap) with surrogates trained only on images of the
members (train.py --part overlap100). The accuracy of the plain ensemble is measured on five random subsets of 256
images, without rounding the adversarial images to 8 bits. Trios are compared, and pairs without RegNet-Y-400MF.
"""
import argparse
import json

import torch
import torch.nn.functional as F
import torchvision.transforms as T

import data
from attacks import ATTACKS
from models import checkpoints, load_models

SUBSETS, SUBSET_SIZE, BATCH_SIZE = (42, 43, 44, 45, 46), 256, 16
SURROGATES = ("trio_sgd_s1", "trio_sgd_overlap100_s1", "pair_sgd_s1", "pair_sgd_overlap100_s1")


@torch.no_grad()
def correct_votes(members, x, y):
    return (sum(F.softmax(m(x), 1) for m in members).argmax(1) == y).sum().item()


def main():
    parser = argparse.ArgumentParser(description="Surrogates trained on images of the ensemble members.")
    parser.add_argument("--data_dir", required=True, help="see data.py")
    parser.add_argument("--model_dir", required=True, help="folder with the checkpoints of train.py")
    parser.add_argument("--ensemble", default="plain_s1")
    parser.add_argument("--out", required=True, help="output file (.json)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = load_models((args.ensemble,) + SURROGATES, "imagenet100", args.model_dir, device)
    members = [models[c] for c in checkpoints(args.ensemble)]
    total = len(data.evaluation_images("imagenet100", args.data_dir, T.ToTensor()))
    correct = {}
    for subset in SUBSETS:
        images, labels, _ = data.load_images("imagenet100", args.data_dir,
                                             data.random_indices(total, SUBSET_SIZE, seed=subset))
        torch.manual_seed(subset)
        for name in SURROGATES:
            surrogates = [models[c] for c in checkpoints(name)]
            for i in range(0, SUBSET_SIZE, BATCH_SIZE):
                x = images[i:i + BATCH_SIZE].float().div(255).to(device)
                y = labels[i:i + BATCH_SIZE].to(device)
                for attack in ("PGD", "MI-FGSM", "CWA"):
                    adversarial = ATTACKS[attack](surrogates, x, y, 10 / 255, 10).detach()
                    key = f"{name}|{attack}"
                    correct[key] = correct.get(key, 0) + correct_votes(members, adversarial, y)
        print(f"subset {SUBSETS.index(subset) + 1} of {len(SUBSETS)} finished", flush=True)

    accuracy = {key: 100 * n / (len(SUBSETS) * SUBSET_SIZE) for key, n in correct.items()}
    with open(args.out, "w") as f:
        json.dump(accuracy, f, indent=1)
    for kind in ("trio", "pair"):
        for attack in ("PGD", "MI-FGSM", "CWA"):
            none, full = accuracy[f"{kind}_sgd_s1|{attack}"], accuracy[f"{kind}_sgd_overlap100_s1|{attack}"]
            print(f"{kind} {attack}: accuracy {none:.1f}% without overlap, {full:.1f}% with overlap, "
                  f"difference {none - full:.1f} points")


if __name__ == "__main__":
    main()
