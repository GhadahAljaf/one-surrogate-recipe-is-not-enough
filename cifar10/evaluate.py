"""Evaluate one trained CIFAR-10 ensemble on the released adversarial images and on those of our own surrogates.

Models, data loading, forward passes and the accuracy measure are the functions of the released code. This script adds
the choice of the round, several sets of adversarial images in one run and the predictions for every image.

    python cifar10/evaluate.py --repo released_code --task optimizer_diverse --round 0 --out results/D_O_round0 \
        --adversarial released=released_code/data/attacks cifar10_sgd=adversarial/cifar10_sgd

Output: <out>.json with the clean accuracy, the conditional robust accuracy (the share of initially correct images that
remain correct) and the accuracy over all images, and <out>.npz with the predicted class of the ensemble and of every
member for each image. All values refer to the soft vote.
"""
import argparse
import ast
import json
import os
import sys

import numpy as np
import torch
from torchvision.transforms import v2 as transforms

ATTACKS = {"MI-SAM": "MI_SAM-eps_8", "MI-CWA": "MI_CommonWeakness-eps_8",
           "MI-CSE": "MI_CosineSimilarityEncourager-eps_8"}
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)                # as in the released code
MEMBERS = 3


def trained_members(repo, log_name, round_number):
    """The log entries of the three members of this round, in order. If a member was logged twice, the last entry
    counts."""
    log = os.path.join(repo, "data", "ray_logs", f"{log_name}.log")
    members = {}
    with open(log) as f:
        for line in f:
            if line.startswith("{") and "'SUCCESS'" in line:
                entry = ast.literal_eval(line.strip())
                if entry["round"] == round_number and entry["config"]["node_count"] == MEMBERS:
                    members[entry["config"]["node_id"]] = entry
    if sorted(members) != list(range(MEMBERS)):
        raise SystemExit(f"{log} has the members {sorted(members)} for round {round_number}, "
                         f"expected {MEMBERS} members")
    return [members[i] for i in range(MEMBERS)]


def checkpoint_path(repo, entry):
    """The path in the log is that of the machine on which the model was trained; keep the part inside the clone."""
    start = entry["path"].find("data/ray_models/")
    folder = os.path.join(repo, entry["path"][start:]) if start >= 0 else entry["path"]
    return os.path.join(folder, "model.pt")


def probabilities(outputs):
    """Softmax of the outputs of one member, computed as in the released evaluation."""
    x = np.asarray(outputs).reshape(-1, 10)
    if np.max(x) > 1 or np.min(x) < 0:
        x = np.exp(x - np.max(x, axis=1)[:, None])
        x = x / x.sum(axis=1)[:, None]
    return x


def main():
    parser = argparse.ArgumentParser(description="Evaluate one trained CIFAR-10 ensemble.")
    parser.add_argument("--repo", required=True, help="prepared clone of the released code with the trained models")
    parser.add_argument("--task", required=True, help="name of the log: optimizer_diverse, architecture_diverse or the "
                                                      "--output_file of the training")
    parser.add_argument("--round", type=int, default=0)
    parser.add_argument("--adversarial", nargs="+", required=True, metavar="NAME=FOLDER",
                        help="sets of adversarial images, each with one folder per attack")
    parser.add_argument("--out", required=True, help="output files without extension")
    args = parser.parse_args()

    sys.path.insert(0, args.repo)
    from eval import batch_size, eval_eff, load_adv_dataset             # the released code
    from utils.eval_utils import get_results
    from utils.nutils import get_dataset, get_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    normalise = transforms.Compose([transforms.ToImage(), transforms.ToDtype(torch.float32, scale=True),
                                    transforms.Normalize(MEAN, STD)])
    clean_images = get_dataset("cifar10", train=False, path=os.path.join(args.repo, "data", "cifar10"), download=False)
    loaders = {"clean": torch.utils.data.DataLoader(clean_images, batch_size=batch_size, num_workers=4)}
    sets = dict(s.split("=", 1) for s in args.adversarial)
    for name, folder in sets.items():
        for attack, subfolder in ATTACKS.items():
            loader = load_adv_dataset(os.path.join(folder, subfolder), transform=normalise)
            if loader is None:
                raise SystemExit(f"Images are missing in {os.path.join(folder, subfolder)}")
            loaders[f"{name}|{attack}"] = loader

    outputs = {}
    members = trained_members(args.repo, args.task, args.round)
    for i, entry in enumerate(members):
        config = entry["config"]
        print(f"member {i}: {config['arch']}, {config['optim']}, {config['sched']}, "
              f"test accuracy {entry['test_acc']:.4f}", flush=True)
        model = get_model("cifar10", config["arch"])
        model.load_state_dict(torch.load(checkpoint_path(args.repo, entry), map_location="cpu"))
        for key, loader in loaders.items():
            outputs[key, i] = eval_eff(model, loader, device=device)

    labels = np.asarray(outputs["clean", 0][1]).reshape(-1)
    predictions = {"labels": labels}
    for key in loaders:
        votes = [probabilities(outputs[key, i][0]) for i in range(MEMBERS)]
        predictions[f"{key}|ensemble"] = np.sum(votes, axis=0).argmax(1).astype(np.uint8)
        predictions.update({f"{key}|member{i}": v.argmax(1).astype(np.uint8) for i, v in enumerate(votes)})
    accuracy = {key: 100 * float((predictions[f"{key}|ensemble"] == labels).mean()) for key in loaders}

    results = {"task": args.task, "round": args.round, "clean_accuracy": accuracy["clean"],
               "members": [{k: e["config"][k] for k in ("arch", "optim", "sched")} for e in members], "adversarial": {}}
    for name in sets:
        # the released function expects the entry of the clean images under this name, before those of the attacks
        cells = {"benign": "clean", **{a: f"{name}|{a}" for a in ATTACKS}}
        data = {cell: {i: {"acc_out": outputs[key, i][0], "labels": outputs[key, i][1]} for i in range(MEMBERS)}
                for cell, key in cells.items()}
        success = get_results(data)["soft"][1:]
        results["adversarial"][name] = {
            "conditional_robust_accuracy": {a: 100 * (1 - float(s)) for a, s in zip(ATTACKS, success)},
            "accuracy_over_all_images": {a: accuracy[f"{name}|{a}"] for a in ATTACKS}}
        print(f"{name}: " + ", ".join(f"{a} {100 * (1 - s):.1f}" for a, s in zip(ATTACKS, success))
              + "  (conditional robust accuracy, %)", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".json", "w") as f:
        json.dump(results, f, indent=1)
    np.savez_compressed(args.out + ".npz", **predictions)
    print(f"saved {args.out}.json and {args.out}.npz")


if __name__ == "__main__":
    main()
