"""Attack surrogates and test ensembles on the adversarial images.

    python imagenet_food/run_attacks.py --dataset imagenet100 --data_dir data/imagenet \
        --model_dir checkpoints/imagenet100 --surrogates trio_sgd_s1 trio_adamw_s1 --ensembles plain_s2 aug_ls_s2 \
        --attacks PGD MI-FGSM CWA --out results/imagenet100_trios.npz

The names of surrogates and ensembles are explained in models.py, the attacks are in attacks.py. For the white-box
attack, give the ensemble as surrogate:  --surrogates plain_s2 --attacks PGD-on-vote --ensembles plain_s2

The images are attacked in blocks of five images per class. Finished blocks are kept in <out>_blocks/, and an
interrupted run continues when the same command is run again. It stops if the options, the evaluation images or a
checkpoint have changed since then. The output file has
    labels, images                      class and index of every evaluation image
    <surrogates>|<attack>|<model>       predicted class, for every ensemble and every member
    size|<surrogates>|<attack>          root mean square of the perturbation in units of 1/255
    colour|<surrogates>|<attack>        share of the perturbation that differs between the colour channels
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

import data
from attacks import ATTACKS, attack_images, perturbation_size_and_colour
from models import MEMBERS, NUM_CLASSES, checkpoints, file_hash, find_checkpoints, load_models, predict

BLOCK = 5               # images per class


def check_settings(folder, settings, hashes):
    """Stop if the blocks in the folder were made with other settings or checkpoints. New surrogates can be added."""
    path = os.path.join(folder, "settings.json")
    earlier = {}
    if os.path.isfile(path):
        with open(path) as f:
            stored = json.load(f)
        earlier = stored.pop("checkpoints", {})
        changed = [c for c in hashes if earlier.get(c, hashes[c]) != hashes[c]]
        if stored != settings or changed:
            raise SystemExit(f"{folder} was made with other " + (f"checkpoints ({', '.join(changed)})" if changed else
                             "settings or images") + "; choose another --out")
    with open(path, "w") as f:
        json.dump({**settings, "checkpoints": {**earlier, **hashes}}, f, indent=1)


def main():
    parser = argparse.ArgumentParser(description="Attack surrogates and test ensembles on the adversarial images.")
    parser.add_argument("--dataset", required=True, choices=sorted(NUM_CLASSES))
    parser.add_argument("--data_dir", required=True, help="see data.py")
    parser.add_argument("--model_dir", required=True, help="folder with the checkpoints of train.py")
    parser.add_argument("--surrogates", nargs="+", required=True)
    parser.add_argument("--ensembles", nargs="+", required=True)
    parser.add_argument("--attacks", nargs="+", default=["PGD", "MI-FGSM"], choices=list(ATTACKS))
    parser.add_argument("--eps", type=int, default=10, help="budget in units of 1/255")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True, help="output file (.npz)")
    parser.add_argument("--num_blocks", type=int, help="only the first blocks (for a quick test)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    images, labels, indices = data.load_images(args.dataset, args.data_dir)
    size = BLOCK * NUM_CLASSES[args.dataset]
    blocks = [slice(i, i + size) for i in range(0, len(images), size)][:args.num_blocks]

    folder = args.out.removesuffix(".npz") + "_blocks"
    os.makedirs(folder, exist_ok=True)
    settings = {k: v for k, v in vars(args).items() if k not in ("data_dir", "model_dir", "out", "num_blocks",
                                                                 "surrogates")}
    settings["images"] = hashlib.sha256(np.ascontiguousarray(images.numpy())).hexdigest()
    files = find_checkpoints(args.surrogates + args.ensembles, args.model_dir)
    check_settings(folder, settings, {c: file_hash(path) for c, path in files.items()})

    ensembles = load_models(args.ensembles, args.dataset, args.model_dir, device)
    for surrogates in args.surrogates:
        white_box = surrogates in args.ensembles
        if not white_box and any(c.startswith(MEMBERS) for c in checkpoints(surrogates)):
            raise SystemExit(f"{surrogates} is an ensemble; for the white-box attack, add it to --ensembles")
        models = ensembles if white_box else load_models([surrogates], args.dataset, args.model_dir, device)
        models = [models[c] for c in checkpoints(surrogates)]
        for k, block in enumerate(blocks):
            path = os.path.join(folder, f"{surrogates}_{k}.npz")
            if os.path.isfile(path):
                continue
            start = time.time()
            x, y = images[block], labels[block]
            attacked = attack_images(args.attacks, models, x, y, args.eps, args.steps, args.seed * 100003 + k, device)
            results = {}
            for attack, adversarial in attacked.items():
                predictions = predict(ensembles, args.ensembles, adversarial, device)
                results.update({f"{surrogates}|{attack}|{name}": p for name, p in predictions.items()})
                results[f"size|{surrogates}|{attack}"], results[f"colour|{surrogates}|{attack}"] = \
                    perturbation_size_and_colour(adversarial, x)
            np.savez_compressed(path + ".tmp.npz", **results)
            os.replace(path + ".tmp.npz", path)
            first = f"{surrogates}|{args.attacks[0]}|{args.ensembles[0]}"
            print(f"{surrogates}: block {k + 1} of {len(blocks)}, {time.time() - start:.0f} s, accuracy of "
                  f"{args.ensembles[0]} under {args.attacks[0]}: {100 * (results[first] == y.numpy()).mean():.1f}%",
                  flush=True)

    used = slice(0, blocks[-1].stop)
    output = {"labels": labels[used].numpy().astype(np.uint8), "images": indices[used].astype(np.int32)}
    for surrogates in args.surrogates:
        parts = [np.load(os.path.join(folder, f"{surrogates}_{k}.npz")) for k in range(len(blocks))]
        output.update({key: np.concatenate([p[key] for p in parts]) for key in parts[0].files})
    np.savez_compressed(args.out, **output)
    print("\naccuracy (%)".ljust(41) + "".join(f"{e:>16}" for e in args.ensembles))
    for surrogates in args.surrogates:
        for attack in args.attacks:
            row = [100 * (output[f"{surrogates}|{attack}|{e}"] == output["labels"]).mean() for e in args.ensembles]
            print(f"{surrogates} {attack}".ljust(40) + "".join(f"{v:>16.1f}" for v in row))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
