"""Divide the training images between the ensemble members and the surrogates.

    python imagenet_food/make_splits.py --dataset food101 --data_dir data/food-101 --out_dir splits/food101

Food-101: within each class, the 750 training images are divided at random into 188 for ResNet-18, 188 for DenseNet-121,
187 for MobileNetV2 and 187 for the surrogates.

ImageNet-100: every member gets a random sample of 427 images per class, so the samples of two members overlap. The
surrogates use images that no member has, at most 350 per class. Further lists replace 25, 50, 75 or 100% of them by
images of the members. The samples of the members depend on the order in which the file system lists the images. The
lists that we used are in splits/imagenet100/ and should not be replaced.
"""
import argparse
import gzip
import json
import os
import random

MEMBERS = ("resnet18", "densenet121", "mobilenet_v2")


def split_food101(data_dir):
    with open(os.path.join(data_dir, "meta", "train.json")) as f:
        train = json.load(f)
    rng = random.Random(101)
    parts = {"resnet18": (0, 188), "densenet121": (188, 376), "mobilenet_v2": (376, 563), "surrogates": (563, 750)}
    lists = {part: [] for part in parts}
    for c in sorted(train):
        names = sorted(train[c])
        rng.shuffle(names)
        for part, (first, last) in parts.items():
            lists[part] += [f"{name}.jpg" for name in names[first:last]]
    return sorted(train), lists


def sample_members(files, per_class=427):
    """One random sample for each member. `files` maps every class to its images in the order of the file system."""
    lists = {}
    for i, member in enumerate(MEMBERS):
        rng = random.Random(1000 + i)
        lists[member] = sorted(f"{c}/{name}" for c in sorted(files) for name in rng.sample(files[c], per_class))
    return lists


def sample_surrogates(files, members, per_class=350):
    """Lists for the surrogates in which 0, 25, 50, 75 and 100% of the images belong to a member."""
    used = {name for names in members.values() for name in names}
    rng = random.Random(7000)
    lists = {}
    for percent in (0, 25, 50, 75, 100):
        chosen = []
        for c in sorted(files):
            names = sorted(f"{c}/{name}" for name in files[c])
            of_members = [name for name in names if name in used]
            others = [name for name in names if name not in used]
            size = min(per_class, len(others))                      # the same for every list
            shared = int(round(percent / 100 * size))
            rng.shuffle(of_members)
            rng.shuffle(others)
            chosen += of_members[:shared] + others[:size - shared]
        lists["surrogates" if percent == 0 else f"overlap{percent}"] = sorted(chosen)
    return lists


def split_imagenet100(data_dir):
    folder = os.path.join(data_dir, "train")
    files = {c: [f for f in os.listdir(os.path.join(folder, c)) if f.lower().endswith(".jpeg")]
             for c in sorted(os.listdir(folder))}
    if len(files) != 100:
        raise SystemExit(f"{folder} has {len(files)} classes; keep every tenth class of ILSVRC-2012 (classes.txt)")
    members = sample_members(files)
    return sorted(files), {**members, **sample_surrogates(files, members)}


def main():
    parser = argparse.ArgumentParser(description="Divide the training images between ensemble members and surrogates.")
    parser.add_argument("--dataset", required=True, choices=["imagenet100", "food101"])
    parser.add_argument("--data_dir", required=True, help="see data.py")
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    classes, lists = (split_food101 if args.dataset == "food101" else split_imagenet100)(args.data_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "classes.txt"), "w") as f:
        f.write("\n".join(classes) + "\n")
    for part, names in lists.items():
        with gzip.GzipFile(os.path.join(args.out_dir, f"{part}.txt.gz"), "wb", mtime=0) as f:
            f.write(("\n".join(names) + "\n").encode())
        print(f"{part}: {len(names)} images")


if __name__ == "__main__":
    main()
