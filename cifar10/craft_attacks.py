"""Craft the three CIFAR-10 attacks MI-SAM, MI-CWA and MI-CSE with a trio of surrogates.

The attacks are those of Chen et al. (ICLR 2024), whose released code is not part of this repository:

    git clone https://github.com/huanranchen/AdversarialAttacks.git attack_code
    git -C attack_code checkout dbac7e7e32844f440876b57e6c0d3bbb95040a80
    python cifar10/craft_attacks.py --repo released_code --attack_repo attack_code \
        --cifar_root released_code/data/cifar10 --out_dir adversarial/cifar10_sgd \
        --models resnet34:<file>,efficientnet_b0:<file>,regnet_y_400mf:<file>

The attack classes run at their default settings (ten steps, momentum 1, no random start) with a budget of 8/255. One
rule is added: if the gradient of a surrogate for an image has a norm of exactly zero, this surrogate contributes no
step for the image in that iteration. Without the rule, the division by the norm gives values that are not finite.

Images are attacked in batches of 16, because two of the attacks normalise their momentum over the batch. The output has
the format of the adversarial images released by Andreina et al.: one folder per attack with batch_<i>.npy (uint8) and
labels.npy. Finished batches are skipped, so an interrupted run can be repeated. The script stops if
the surrogates, the images or the budget have changed since then. Use one GPU (CUDA_VISIBLE_DEVICES).
"""
import argparse
import hashlib
import json
import os
import re
import subprocess

import numpy as np
import torch
import torchvision
import torchvision.transforms as T

from surrogates import Surrogate

COMMIT = "dbac7e7e32844f440876b57e6c0d3bbb95040a80"
ATTACKS = ("MI_SAM", "MI_CommonWeakness", "MI_CosineSimilarityEncourager")
BATCH_SIZE = 16


class TorchWithNonzeroNorm:
    """The torch module for the attack code, except that norm() returns 1 instead of 0."""

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def norm(*args, **kwargs):
        norm = torch.norm(*args, **kwargs)
        zero = norm == 0
        return norm + zero.to(norm.dtype) if zero.any() else norm


def load_attack_classes(attack_repo):
    """Run the source files that define the attack classes and return their names.

    Their imports are skipped: `utils` would collide with the package of the same name in the other released code. All
    files share one namespace instead.
    """
    head = subprocess.run(["git", "-C", attack_repo, "rev-parse", "HEAD"], capture_output=True, text=True)
    commit = head.stdout.strip()
    if commit != COMMIT:
        raise SystemExit(f"{attack_repo} is at commit {commit or 'unknown'}, expected {COMMIT}")
    folder = os.path.join(attack_repo, "attacks")
    package_imports = [r"from \.", r"from attacks\.utils import"]
    files = [("utils.py", []), ("AdversarialInput/AdversarialInputBase.py", []),
             ("AdversarialInput/utils.py", [r"from utils\.plot"]),
             ("AdversarialInput/CommonWeakness.py", package_imports),
             ("AdversarialInput/SharpnessAware.py", package_imports)]
    names = {"__name__": "attack_code"}
    for name, skipped in files:
        path = os.path.join(folder, name)
        with open(path) as f:
            lines = [line for line in f.read().splitlines() if not any(re.match(p, line) for p in skipped)]
        exec(compile("\n".join(lines), path, "exec"), names)
    names["torch"] = TorchWithNonzeroNorm()
    if not torch.cuda.is_available():                       # the released class places its models on GPUs
        def keep_on_cpu(self):
            for model in self.models:
                model.device = torch.device("cpu")
        names["AdversarialInputAttacker"].model_distribute = keep_on_cpu
    return names


def to_uint8(adversarial, clean, eps):
    """Round to 8 bits and keep the images within the budget. `eps` is in units of 1/255."""
    original = np.rint(clean * 255)
    invalid = ~np.isfinite(adversarial)
    if invalid.any():
        print(f"WARNING: {invalid.any(axis=(1, 2, 3)).sum()} images contain values that are not finite; these pixels "
              "stay unchanged", flush=True)
        adversarial = np.where(invalid, original / 255, adversarial)
    rounded = np.clip(np.rint(adversarial * 255), original - eps, original + eps)
    return np.clip(rounded, 0, 255).astype(np.uint8)


def check_settings(path, settings):
    """Stop if the batches in the output folder were made with other settings."""
    if os.path.isfile(path):
        with open(path) as f:
            if json.load(f) != settings:
                raise SystemExit(f"{os.path.dirname(path)} was made with other surrogates, images or another budget; "
                                 "choose another --out_dir")
    with open(path, "w") as f:
        json.dump(settings, f, indent=1)


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Craft MI-SAM, MI-CWA and MI-CSE with a trio of CIFAR-10 surrogates.")
    parser.add_argument("--repo", required=True, help="clone of the released code of Andreina et al.")
    parser.add_argument("--attack_repo", required=True, help="clone of the released code of Chen et al.")
    parser.add_argument("--cifar_root", required=True, help="folder that contains cifar-10-batches-py")
    parser.add_argument("--models", required=True, help="arch:file for every surrogate, separated by commas")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--attacks", default=",".join(ATTACKS))
    parser.add_argument("--eps", type=int, default=8, help="budget in units of 1/255")
    parser.add_argument("--num_batches", type=int, help="only attack the first batches (for a quick test)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    classes = load_attack_classes(args.attack_repo)
    files = dict(m.split(":", 1) for m in args.models.split(","))
    surrogates = [Surrogate(args.repo, arch, path) for arch, path in files.items()]
    dataset = torchvision.datasets.CIFAR10(args.cifar_root, train=False, transform=T.ToTensor())
    labels = np.array(dataset.targets, dtype=np.int64)
    batches = -(-len(dataset) // BATCH_SIZE)

    os.makedirs(args.out_dir, exist_ok=True)
    check_settings(os.path.join(args.out_dir, "settings.json"), {
        "surrogates": {a: [os.path.basename(p), file_hash(p)] for a, p in files.items()}, "eps": f"{args.eps}/255",
        "batch_size": BATCH_SIZE, "attack_code": COMMIT, "images": hashlib.sha256(dataset.data).hexdigest()})
    for name in args.attacks.split(","):
        folder = os.path.join(args.out_dir, f"{name}-eps_{args.eps}")
        os.makedirs(folder, exist_ok=True)
        attack = classes[name](surrogates, epsilon=args.eps / 255)
        for i in range(min(batches, args.num_batches or batches)):
            path = os.path.join(folder, f"batch_{i}.npy")
            if os.path.isfile(path):
                continue
            images = range(i * BATCH_SIZE, min((i + 1) * BATCH_SIZE, len(dataset)))
            x = torch.stack([dataset[j][0] for j in images]).to(device)
            y = torch.tensor(labels[list(images)]).to(device)
            adversarial = attack(x.clone(), y).detach().cpu().numpy()
            temporary = os.path.join(args.out_dir, f"{name}_{i}.tmp.npy")   # not in the folder that evaluate.py reads
            np.save(temporary, to_uint8(adversarial, x.cpu().numpy(), args.eps))
            os.replace(temporary, path)
            if (i + 1) % 50 == 0:
                print(f"{name}: {i + 1} of {batches} batches", flush=True)
        if all(os.path.isfile(os.path.join(folder, f"batch_{i}.npy")) for i in range(batches)):
            np.save(os.path.join(folder, "labels.npy"), labels)
            print(f"{name}: finished, saved in {folder}", flush=True)


if __name__ == "__main__":
    main()
