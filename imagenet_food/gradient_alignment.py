"""Alignment of the input gradients of surrogate trios and ensembles on clean images.

    python imagenet_food/gradient_alignment.py --dataset imagenet100 --data_dir data/imagenet \
        --model_dir checkpoints/imagenet100 --surrogates trio_sgd_s1 trio_adamw_s1 --ensembles plain_s2 aug_ls_s2 \
        --out results/imagenet100_alignment.npz

All gradients are those of the cross-entropy loss with the true label. The output file has, for every image of five
random subsets of 256 images, the cosine similarity
    <surrogates>|<ensemble>|pairs         of a surrogate and a member, averaged over all pairs
    <surrogates>|<ensemble>|members       of the mean surrogate gradient and a member, averaged over the members
    <surrogates>|<ensemble>|mean_member   of the mean surrogate gradient and the mean gradient of the members
    <surrogates>|<ensemble>|vote          of the mean surrogate gradient and the gradient of the soft-vote loss
"""
import argparse
from itertools import product

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T

import data
from attacks import input_gradient
from models import NUM_CLASSES, checkpoints, load_models

SUBSETS, SUBSET_SIZE = (42, 43, 44, 45, 46), 256
BATCH_SIZE = 8


def vote_gradient(members, x, y):
    x = x.clone().detach().requires_grad_(True)
    probability = sum(F.softmax(m(x), 1) for m in members) / len(members)
    return torch.autograd.grad(F.nll_loss(torch.log(probability.clamp_min(1e-12)), y), x)[0]


def cosine(a, b):
    """Cosine similarity for every image."""
    return F.cosine_similarity(a.flatten(1), b.flatten(1), dim=1, eps=1e-12)


def mean(tensors):
    return torch.stack(list(tensors)).mean(0)


def main():
    parser = argparse.ArgumentParser(description="Gradient alignment of surrogate trios and ensembles.")
    parser.add_argument("--dataset", required=True, choices=sorted(NUM_CLASSES))
    parser.add_argument("--data_dir", required=True, help="see data.py")
    parser.add_argument("--model_dir", required=True, help="folder with the checkpoints of train.py")
    parser.add_argument("--surrogates", nargs="+", required=True)
    parser.add_argument("--ensembles", nargs="+", required=True)
    parser.add_argument("--out", required=True, help="output file (.npz)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = load_models(args.surrogates + args.ensembles, args.dataset, args.model_dir, device)
    total = len(data.evaluation_images(args.dataset, args.data_dir, T.ToTensor()))
    output = {}
    for subset in SUBSETS:
        images, labels, _ = data.load_images(args.dataset, args.data_dir,
                                             data.random_indices(total, SUBSET_SIZE, seed=subset))
        for i in range(0, len(images), BATCH_SIZE):
            x = images[i:i + BATCH_SIZE].float().div(255).to(device)
            y = labels[i:i + BATCH_SIZE].to(device)
            gradient = {name: input_gradient(model, x, y) for name, model in models.items()}
            for ensemble in args.ensembles:
                members = [gradient[c] for c in checkpoints(ensemble)]
                vote = vote_gradient([models[c] for c in checkpoints(ensemble)], x, y)
                for name in args.surrogates:
                    surrogates = [gradient[c] for c in checkpoints(name)]
                    attacker = mean(surrogates)
                    values = {"pairs": mean(mean(cosine(s, m) for s in surrogates) for m in members),
                              "members": mean(cosine(attacker, m) for m in members),
                              "mean_member": cosine(attacker, mean(members)), "vote": cosine(attacker, vote)}
                    for measure, value in values.items():
                        output.setdefault(f"{name}|{ensemble}|{measure}", []).append(value.cpu().numpy())
        print(f"subset {SUBSETS.index(subset) + 1} of {len(SUBSETS)} finished", flush=True)

    output = {key: np.concatenate(parts).astype(np.float32) for key, parts in output.items()}
    np.savez_compressed(args.out, **output)
    for ensemble, name in product(args.ensembles, args.surrogates):
        row = {m: output[f"{name}|{ensemble}|{m}"].mean() for m in ("pairs", "members", "mean_member", "vote")}
        print(f"{ensemble:<14}{name:<18}" + "  ".join(f"{m} {v:.4f}" for m, v in row.items()))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
