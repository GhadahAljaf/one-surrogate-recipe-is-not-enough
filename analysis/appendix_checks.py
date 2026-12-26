"""Table A1 and the supplementary analyses of the appendix: clean accuracy of the surrogates, gradient alignment,
mixed ensembles and training-data overlap."""
import json
import os
from itertools import product

import numpy as np

from common import (PREDICTIONS, SEEDS, SINGLE_ATTACKS, TITLES, TRIO_ATTACKS, Predictions, largest_and_smallest, number,
                    print_table, runs)

ROWS = [("SGD recipe", "resnet34", "sgd"), ("AdamW recipe", "resnet34", "adamw"), ("Narrower crop", "resnet34", "crop"),
        ("Colour augmentation", "resnet34", "colour"), ("Modified augmentation", "resnet34", "aug"),
        ("Modified augmentation, LS", "resnet34", "aug_ls"), ("Label smoothing", "resnet34", "ls"),
        ("TrivialAugment", "resnet34", "trivialaugment"), ("AdamW settings", "resnet34", "adamw_optimizer"),
        ("Mixup", "resnet34", "mixup"), ("Mixup control", "resnet34", "mixup_one_label")]
ROWS += [(f"{title}, {recipe_title}", arch, recipe)
         for title, arch in (("EfficientNet-B0", "efficientnet_b0"), ("RegNet-Y-400MF", "regnet_y_400mf"))
         for recipe_title, recipe in (("SGD recipe", "sgd"), ("AdamW recipe", "adamw"),
                                      ("TrivialAugment", "trivialaugment"))]
MIXED = ("mixed_ppa", "mixed_pap", "mixed_app", "mixed_paa", "mixed_apa", "mixed_aap")


def clean_accuracy(p, dataset, arch, recipe):
    """Clean accuracy (%) of the three runs, or None if this surrogate was not trained."""
    names = [f"clean|{run.replace('single', arch)}" for run in runs(dataset, recipe)]
    return [float(p.share([name])) for name in names] if names[0] in p.values else None


def table_a1():
    clean = {dataset: Predictions(f"{dataset}_clean") for dataset in TITLES}
    rows = []
    for title, arch, recipe in ROWS:
        values = [clean_accuracy(clean[dataset], dataset, arch, recipe) for dataset in TITLES]
        rows.append([title] + [f"{number(min(v))}-{number(max(v))}" if v else "--" for v in values])
    print_table("TABLE A1: clean accuracy of the surrogates (%), range over three runs",
                ["Surrogate"] + list(TITLES.values()), rows, (36, 16, 16))
    return clean


def adjusted_interaction(clean, dataset, recipes):
    """Interaction of the modified augmentation with and without a common slope on the clean accuracy of the surrogates.

    The gap (plain minus aug-only) of every surrogate run is modelled by one level per recipe plus the common slope.
    """
    p = Predictions(f"{dataset}_single")
    names = [run for recipe in recipes for run in runs(dataset, recipe)]
    level = np.repeat(np.eye(len(recipes)), 3, axis=0)
    accuracy = np.concatenate([clean_accuracy(clean[dataset], dataset, "resnet34", recipe) for recipe in recipes])
    contrast = np.array([{"aug": 1, "sgd": -1}.get(recipe, 0) for recipe in recipes])
    result = []
    for seed in SEEDS[dataset]:
        for a in SINGLE_ATTACKS:
            gap = np.array([float(p.accuracy([run], (a,), "plain", (seed,)) - p.accuracy([run], (a,), "aug", (seed,)))
                            for run in names])
            with_slope = np.linalg.lstsq(np.column_stack([level, accuracy - accuracy.mean()]), gap, rcond=None)[0]
            without = np.linalg.lstsq(level, gap, rcond=None)[0]
            result.append((contrast @ with_slope[:-1], contrast @ without))
    adjusted, plain = zip(*result)
    print(f"{TITLES[dataset]}: interaction of the modified augmentation with clean accuracy held fixed "
          f"{largest_and_smallest(adjusted)} points, without this adjustment {largest_and_smallest(plain)}")


def gradient_alignment():
    """Does the trio with the higher alignment leave the lower accuracy? 36 comparisons of the two recipes."""
    p = Predictions("imagenet100_trios")
    with np.load(os.path.join(PREDICTIONS, "imagenet100_alignment.npz")) as f:
        alignment = {key: float(f[key].mean(dtype=float)) for key in f.files}
    measures = {"pairs": "pairs of surrogates and members", "members": "mean gradient and members",
                "mean_member": "mean gradient and mean member gradient", "vote": "mean gradient and vote"}
    print()
    for measure, title in measures.items():
        agree = []
        for kind, seed in product(("plain", "aug_ls"), SEEDS["imagenet100"]):
            for sgd, adamw in zip(*(runs("imagenet100", recipe, "trio") for recipe in ("sgd", "adamw"))):
                more = alignment[f"{adamw}|{kind}_s{seed}|{measure}"] > alignment[f"{sgd}|{kind}_s{seed}|{measure}"]
                for a in TRIO_ATTACKS:
                    less = p.accuracy([adamw], (a,), kind, (seed,)) < p.accuracy([sgd], (a,), kind, (seed,))
                    agree.append(more == less)
        print(f"alignment, {title}: higher alignment and lower accuracy in {sum(agree)} of {len(agree)} comparisons")


def mixed_ensembles():
    """Images classified correctly under all 18 attacks of both recipes, for mixtures of plain and aug+LS members.

    The letters name the ensembles from which the ResNet-18, DenseNet-121 and MobileNetV2 members are taken.
    """
    accuracy = {}
    for dataset in TITLES:
        p = Predictions(f"{dataset}_trios")
        attacks = [f"{trio}|{a}" for recipe in ("sgd", "adamw") for trio in runs(dataset, recipe, "trio")
                   for a in TRIO_ATTACKS]
        for kind in ("plain", "aug_ls", *MIXED):
            survive = [np.all([p.correct(f"{a}|{kind}_s{s}") for a in attacks], axis=0) for s in SEEDS[dataset]]
            accuracy[dataset, kind] = 100 * np.mean(survive, axis=1)
    ahead = {(dataset, kind): np.concatenate([accuracy[dataset, kind] - accuracy[dataset, pure]
                                              for pure in ("plain", "aug_ls")])
             for dataset in TITLES for kind in MIXED}
    better = [kind for kind in MIXED if all(ahead[dataset, kind].min() > 0 for dataset in TITLES)]
    print(f"\nmixed ensembles ahead of both pure ones for both seeds on both datasets: "
          f"{', '.join(kind[6:].upper() for kind in better)}")
    for dataset, title in TITLES.items():
        lead = np.concatenate([ahead[dataset, kind] for kind in better])
        highest = max(accuracy[dataset, kind].max() for kind in better)
        print(f"{title}: ahead by {largest_and_smallest(lead)} points, accuracy at most {number(highest)}%")


def training_data_overlap():
    """Do surrogates trained on images of the members lower the accuracy more?"""
    with open(os.path.join(PREDICTIONS, "imagenet100_overlap.json")) as f:
        accuracy = json.load(f)
    loss = [accuracy[f"{kind}_sgd_s1|{a}"] - accuracy[f"{kind}_sgd_overlap100_s1|{a}"]
            for kind in ("trio", "pair") for a in TRIO_ATTACKS]
    print(f"\nsurrogates trained on images of the members lower the accuracy by {largest_and_smallest(loss)} "
          f"points more")


if __name__ == "__main__":
    accuracies = table_a1()
    print()
    adjusted_interaction(accuracies, "imagenet100", ("sgd", "aug", "ls", "aug_ls", "adamw_optimizer"))
    adjusted_interaction(accuracies, "food101", ("sgd", "aug"))
    gradient_alignment()
    mixed_ensembles()
    training_data_overlap()
