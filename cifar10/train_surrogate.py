"""Train one CIFAR-10 surrogate with the SGD or the AdamW recipe.

The training images are the 50,000 training images of CIFAR-10 or 50,000 ImageNet images from CINIC-10 (cinic10.py).
Both recipes train for 40 epochs with batch size 128 in full precision.

    python cifar10/train_surrogate.py --repo released_code --cifar_root released_code/data/cifar10 \
        --arch resnet34 --recipe sgd --seed 1 --out_dir checkpoints/cifar10
    python cifar10/train_surrogate.py ... --images cinic10 --cinic_root data/cinic10 --cinic_cache data/cinic50k.npz

Output: <arch>_<images>_<recipe>_s<seed>.pth (weights after the last epoch) and a .json file with the training log and
the accuracy on the CIFAR-10 test images. An interrupted training continues when the same command is run again.
"""
import argparse
import json
import os
import time

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import cinic10
from surrogates import MEAN, STD, SURROGATES, build_surrogate

BATCH_SIZE = 128


def training_transform(recipe):
    if recipe == "sgd":                                     # the augmentation of the released defenders
        augmentation = [T.RandomHorizontalFlip(), T.RandomResizedCrop(32)]
    else:                                                   # the modified augmentation
        augmentation = [T.RandomResizedCrop(32, scale=(0.35, 1.0)), T.RandomHorizontalFlip(),
                        T.ColorJitter(0.4, 0.4, 0.4, 0.1), T.RandomGrayscale(p=0.1)]
    return T.Compose(augmentation + [T.ToTensor(), T.Normalize(MEAN, STD)])


def build_optimizer(recipe, parameters, epochs):
    if recipe == "sgd":
        optimizer = torch.optim.SGD(parameters, lr=0.1, momentum=0.9, weight_decay=1e-4)
        return optimizer, torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    optimizer = torch.optim.AdamW(parameters, lr=1e-3, weight_decay=0.05)
    return optimizer, torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[int(epochs * 0.5), int(epochs * 0.75)], gamma=0.1)


class ArrayImages(Dataset):
    """Images from an array, passed to the transform as PIL images like those of torchvision's CIFAR10."""

    def __init__(self, images, labels, transform):
        self.images, self.labels, self.transform = images, labels.tolist(), transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.transform(Image.fromarray(self.images[i])), self.labels[i]


def training_images(args):
    transform = training_transform(args.recipe)
    if args.images == "cifar10":
        return torchvision.datasets.CIFAR10(args.cifar_root, train=True, transform=transform)
    if not args.cinic_root and not (args.cinic_cache and os.path.isfile(args.cinic_cache)):
        raise SystemExit("--images cinic10 needs --cinic_root")
    return ArrayImages(*cinic10.load_images(args.cinic_root, args.cinic_cache), transform)


@torch.no_grad()
def test_accuracy(net, cifar_root, device):
    """Accuracy (%) on the 10,000 CIFAR-10 test images."""
    dataset = torchvision.datasets.CIFAR10(cifar_root, train=False,
                                           transform=T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)]))
    net.eval()
    correct = 0
    for x, y in DataLoader(dataset, batch_size=500, num_workers=2):
        correct += (net(x.to(device)).argmax(1).cpu() == y).sum().item()
    return 100 * correct / len(dataset)


def main():
    parser = argparse.ArgumentParser(description="Train one CIFAR-10 surrogate with the SGD or the AdamW recipe.")
    parser.add_argument("--repo", required=True, help="clone of the released code (for the CIFAR-10 architectures)")
    parser.add_argument("--cifar_root", required=True, help="folder that contains cifar-10-batches-py")
    parser.add_argument("--arch", required=True, choices=sorted(SURROGATES))
    parser.add_argument("--recipe", required=True, choices=["sgd", "adamw"])
    parser.add_argument("--images", default="cifar10", choices=["cifar10", "cinic10"],
                        help="source of the training images")
    parser.add_argument("--cinic_root", help="folder of CINIC-10 that contains train/<class>/")
    parser.add_argument("--cinic_cache", help="file that keeps the selected CINIC-10 images after the first use")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = device == "cuda"
    name = f"{args.arch}_{args.images}_{args.recipe}_s{args.seed}"
    os.makedirs(args.out_dir, exist_ok=True)
    weights = os.path.join(args.out_dir, f"{name}.pth")
    state_file = os.path.join(args.out_dir, f"{name}_state.pt")
    if os.path.isfile(weights):
        print(f"{name} is already trained")
        return

    torch.manual_seed(args.seed)
    dataset = training_images(args)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, generator=generator, num_workers=args.workers,
                        pin_memory=device == "cuda", persistent_workers=args.workers > 0)
    net = build_surrogate(args.repo, args.arch).to(device)
    optimizer, scheduler = build_optimizer(args.recipe, net.parameters(), args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1 if args.recipe == "adamw" else 0.0)
    log = {"name": name, "epochs": args.epochs, "seed": args.seed, "training_images": len(dataset), "history": []}

    first_epoch = 0
    if os.path.isfile(state_file):
        state = torch.load(state_file, map_location=device)
        if state["log"]["epochs"] != args.epochs:
            raise SystemExit(f"{state_file} was started with --epochs {state['log']['epochs']}")
        net.load_state_dict(state["net"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        generator.set_state(state["generator"].cpu())
        log, first_epoch = state["log"], state["epoch"]
        print(f"{name}: continuing after epoch {first_epoch}")

    for epoch in range(first_epoch, args.epochs):
        start = time.time()
        net.train()
        total_loss = correct = seen = 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            output = net(x)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (output.argmax(1) == y).sum().item()
            seen += len(y)
        scheduler.step()
        log["history"].append({"epoch": epoch + 1, "loss": total_loss / seen, "train_accuracy": 100 * correct / seen})
        print(f"{name}  epoch {epoch + 1}/{args.epochs}  loss {total_loss / seen:.3f}  "
              f"training accuracy {100 * correct / seen:.1f}%  {time.time() - start:.0f} s", flush=True)
        torch.save({"net": net.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "generator": generator.get_state(), "epoch": epoch + 1, "log": log}, state_file + ".tmp")
        os.replace(state_file + ".tmp", state_file)

    log["test_accuracy"] = test_accuracy(net, args.cifar_root, device)
    torch.save(net.state_dict(), weights)
    with open(os.path.join(args.out_dir, f"{name}.json"), "w") as f:
        json.dump(log, f, indent=1)
    os.remove(state_file)
    print(f"{name}: {log['test_accuracy']:.2f}% on the CIFAR-10 test images, saved {weights}")


if __name__ == "__main__":
    main()
