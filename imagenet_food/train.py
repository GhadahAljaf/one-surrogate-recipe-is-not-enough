"""Train one surrogate or one ensemble member on ImageNet-100 or Food-101.

    python imagenet_food/train.py --dataset imagenet100 --data_dir data/imagenet --arch resnet34 --recipe adamw \
        --seed 1 --out_dir checkpoints/imagenet100

The architecture decides the role. ResNet-18, DenseNet-121 and MobileNetV2 are ensemble members, each with its own
training images. ResNet-34, EfficientNet-B0 and RegNet-Y-400MF are surrogates, which share one set of images. Members
train with batch size 64 and mixed precision, surrogates with batch size 128 and full precision. The recipes are in
recipes.py; ensemble members use plain, ls, aug, aug_ls or colour.

Output: <arch>_<recipe>_s<seed>.pth (weights after the last epoch) and a .json file with the training log and the
accuracy on the evaluation images. An interrupted training continues when the same command is run again.
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

import data
from models import MEMBERS, NUM_CLASSES, SURROGATES
from recipes import MIXUP_ALPHA, RECIPES, build_optimizer, training_transform


def mix(x, y, weight, partner, labels):
    """Mixup of a batch with its permutation `partner`: the images and their labels as a list of (weight, classes)."""
    x = weight * x + (1 - weight) * x[partner]
    if labels == "both":
        return x, [(weight, y), (1 - weight, y[partner])]
    return x, [(1.0, y if weight >= 0.5 else y[partner])]


@torch.no_grad()
def accuracy(model, images, device, amp):
    model.eval()
    correct = 0
    for x, y in DataLoader(images, batch_size=128, num_workers=2):
        with torch.autocast("cuda", enabled=amp):
            correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
    return 100 * correct / len(images)


def main():
    parser = argparse.ArgumentParser(description="Train one surrogate or one ensemble member.")
    parser.add_argument("--dataset", required=True, choices=sorted(NUM_CLASSES))
    parser.add_argument("--data_dir", required=True, help="see data.py")
    parser.add_argument("--arch", required=True, choices=MEMBERS + SURROGATES)
    parser.add_argument("--recipe", required=True, choices=list(RECIPES))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--part", help="other training images, for example overlap50 (default: those of the role)")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--workers", type=int, default=4, help="also changes the random numbers of the augmentation")
    parser.add_argument("--evaluate_every", type=int, default=0,
                        help="also measure the accuracy on 2,000 evaluation images after every n epochs")
    args = parser.parse_args()

    member = args.arch in MEMBERS
    recipe, batch_size = RECIPES[args.recipe], 64 if member else 128
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = member and device == "cuda"
    part = args.part or (args.arch if member else "surrogates")
    name = f"{args.arch}_{args.recipe}" + (f"_{args.part}" if args.part else "") + f"_s{args.seed}"
    os.makedirs(args.out_dir, exist_ok=True)
    weights, state_file = (os.path.join(args.out_dir, name + end) for end in (".pth", "_state.pt"))
    if os.path.isfile(weights):
        print(f"{name} is already trained")
        return

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    images = data.training_images(args.dataset, args.data_dir, part, training_transform(recipe))
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(images, batch_size=batch_size, shuffle=True, generator=generator, num_workers=args.workers,
                        pin_memory=device == "cuda")
    evaluation = data.evaluation_images(args.dataset, args.data_dir, T.Compose(
        [*data.CENTRE_CROP, T.ToTensor(), T.Normalize(data.MEAN, data.STD)]))
    subset = Subset(evaluation, data.random_indices(len(evaluation), 2000, seed=42).tolist())

    model = torchvision.models.get_model(args.arch, weights=None, num_classes=NUM_CLASSES[args.dataset]).to(device)
    optimizer, scheduler = build_optimizer(recipe, model.parameters(), args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    log = {"name": name, "dataset": args.dataset, "part": part, "training_images": len(images), "seed": args.seed,
           "epochs": args.epochs, "batch_size": batch_size, "mixed_precision": amp, "history": []}

    first_epoch = 0
    if os.path.isfile(state_file):
        state = torch.load(state_file, map_location="cpu", weights_only=False)
        if state["log"]["epochs"] != args.epochs:
            raise SystemExit(f"{state_file} was started with --epochs {state['log']['epochs']}")
        for key, target in (("model", model), ("optimizer", optimizer), ("scheduler", scheduler), ("scaler", scaler)):
            target.load_state_dict(state[key])
        generator.set_state(state["generator"])
        log, first_epoch = state["log"], state["epoch"]
        print(f"{name}: continuing after epoch {first_epoch}")

    print(f"{name}: {len(images)} images, {args.epochs} epochs, batch size {batch_size}, mixed precision {amp}")
    for epoch in range(first_epoch, args.epochs):
        start = time.time()
        model.train()
        mixing = np.random.default_rng([args.seed, epoch])            # weights and partners for Mixup
        total_loss = correct = seen = 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            labels = [(1.0, y)]
            if recipe.mixup:
                weight = float(mixing.beta(MIXUP_ALPHA, MIXUP_ALPHA))
                partner = torch.as_tensor(mixing.permutation(len(y)), device=device)
                x, labels = mix(x, y, weight, partner, recipe.mixup)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp):
                output = model(x)
                loss = sum(w * F.cross_entropy(output, t, label_smoothing=recipe.label_smoothing) for w, t in labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(y)
            correct += sum(w * (output.argmax(1) == t).sum().item() for w, t in labels)
            seen += len(y)
        scheduler.step()

        entry = {"epoch": epoch + 1, "loss": total_loss / seen, "training_accuracy": 100 * correct / seen}
        if args.evaluate_every and (epoch + 1) % args.evaluate_every == 0:
            entry["evaluation_accuracy"] = accuracy(model, subset, device, amp)
        log["history"].append(entry)
        print(f"{name}  " + "  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in entry.items())
              + f"  ({time.time() - start:.0f} s)", flush=True)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "log": log, "epoch": epoch + 1,
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "generator": generator.get_state()}, state_file + ".tmp")
        os.replace(state_file + ".tmp", state_file)

    balanced = Subset(evaluation, data.balanced_indices(evaluation.labels).tolist())
    log["evaluation_accuracy"] = accuracy(model, balanced, device, amp)
    torch.save(model.state_dict(), weights)
    with open(os.path.join(args.out_dir, name + ".json"), "w") as f:
        json.dump(log, f, indent=1)
    os.remove(state_file)
    print(f"{name}: {log['evaluation_accuracy']:.2f}% on {len(balanced)} evaluation images, saved {weights}")


if __name__ == "__main__":
    main()
