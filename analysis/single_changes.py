"""Table 3 and the text on aug+LS and on images without clean mistakes: single changes of the surrogate recipe.

On ImageNet-100, the attacks from the surrogates with only the narrower crop or only colour augmentation were made
twice, because the adversarial images of the first run were not kept. The second run covers the ensembles plain,
aug-only and colour-only. Results for aug+LS and LS-only under these surrogates come from the first run, together with
the plain ensembles of that run.
"""
import numpy as np

from common import (NAMES, SEEDS, SINGLE_ATTACKS, TITLES, Predictions, number, print_table, ranking_interval, reverses,
                    runs, with_interval)

CHANGES = {"sgd": "SGD recipe", "adamw_optimizer": "AdamW settings", "ls": "Label smoothing", "mixup": "Mixup",
           "mixup_one_label": "Mixup control", "trivialaugment": "TrivialAugment", "crop": "Narrower crop",
           "colour": "Colour augmentation", "aug": "Modified augmentation", "aug_ls": "Modified augmentation, LS"}
PARTS = [("imagenet100", "aug", list(CHANGES)), ("imagenet100", "colour", ["sgd", "crop", "colour"]),
         ("food101", "aug", ["sgd", "crop", "colour", "aug"])]


def gap(p, recipe, kind, attacks=SINGLE_ATTACKS, seeds=None):
    surrogates = runs(p.dataset, recipe)
    return p.accuracy(surrogates, attacks, kind, seeds) - p.accuracy(surrogates, attacks, "plain", seeds)


def bounds(p, recipe, kind, attacks=SINGLE_ATTACKS, seeds=None):
    return ranking_interval(p.lead(runs(p.dataset, recipe), attacks, kind, seeds))


def change_table(p, kind, recipes):
    rows = []
    for recipe in recipes:
        row = [CHANGES[recipe]]
        for a in SINGLE_ATTACKS:
            row += [number(p.accuracy(runs(p.dataset, recipe), (a,), k)) for k in ("plain", kind)]
            row.append(number(gap(p, recipe, kind, (a,)), True))
        rows.append(row + [with_interval(gap(p, recipe, kind), bounds(p, recipe, kind))])
    header = ["Surrogates"] + ["Plain", "Other", "Gap"] * 2 + ["Mean gap"]
    print_table(f"TABLE 3, {TITLES[p.dataset]}, {NAMES[kind]} ensembles (left: PGD, right: MI-FGSM)", header, rows,
                (28, 7, 7, 8, 7, 7, 8, 24))


def text_numbers(p, first_run=None):
    print(f"\nTEXT, {TITLES[p.dataset]}")
    changes = [r for r in CHANGES if r not in ("sgd", "aug_ls") and f"{runs(p.dataset, r)[0]}|PGD|aug_s2" in p.values]
    for recipe in changes:
        moves = [gap(p, recipe, "aug", (a,)) - gap(p, "sgd", "aug", (a,)) for a in SINGLE_ATTACKS]
        everywhere = all(reverses(bounds(p, "sgd", "aug", (a,), (s,)), bounds(p, recipe, "aug", (a,), (s,)))
                         for a in SINGLE_ATTACKS for s in SEEDS[p.dataset])
        print(f"{CHANGES[recipe]}: gap of aug-only changes by {number(moves[0], True)} (PGD) and "
              f"{number(moves[1], True)} (MI-FGSM), reversal for every seed and attack: {everywhere}")
    for recipe in ["sgd"] + changes:
        q = first_run if first_run and recipe in ("crop", "colour") else p
        print(f"aug+LS minus plain, {CHANGES[recipe]}: {number(gap(q, recipe, 'aug_ls'), True)}")
    if p.dataset == "imagenet100":
        for kind in ("plain", "colour"):
            accuracy = [p.accuracy(runs(p.dataset, r), SINGLE_ATTACKS, kind) for r in ("sgd", "colour")]
            change = number(accuracy[1] - accuracy[0], True)
            print(f"colour augmentation in the surrogates, mean of PGD and MI-FGSM, {NAMES[kind]}: {change}")
        for recipe in ("sgd", "colour"):
            result = with_interval(gap(p, recipe, "colour"), bounds(p, recipe, "colour"))
            print(f"colour-only minus plain, mean of PGD and MI-FGSM, {CHANGES[recipe]}: {result}")
        everywhere = all(reverses(bounds(p, "sgd", "colour", (a,), (s,)), bounds(p, "colour", "colour", (a,), (s,)))
                         for a in SINGLE_ATTACKS for s in SEEDS[p.dataset])
        print(f"colour-only against plain, reversal for every seed and attack: {everywhere}")


def mean_over_both(p, kind):
    """Colour augmentation in the surrogates: the mean of plain and another type hardly moves, but their gap does."""
    means = {}
    for recipe in ("sgd", "colour"):
        means[recipe] = [(p.accuracy([s], SINGLE_ATTACKS, "plain") + p.accuracy([s], SINGLE_ATTACKS, kind)) / 2
                         for s in runs(p.dataset, recipe)]
    before, after = (sum(means[r]) / 3 for r in ("sgd", "colour"))
    ranges = [number(max(m) - min(m)) for m in means.values()]
    shift = number(gap(p, "colour", kind) - gap(p, "sgd", kind), True)
    print(f"mean of plain and {NAMES[kind]}: {number(before)} (SGD recipe), {number(after)} (colour augmentation), "
          f"range over the runs {ranges[0]} and {ranges[1]}, change of the gap {shift}")


def without_clean_mistakes(p):
    """The reversal on images that all surrogates and ensembles of the comparison classify correctly when clean."""
    clean, dataset = Predictions(f"{p.dataset}_clean"), p.dataset
    names = [s.replace("single", "resnet34") for r in ("sgd", "aug") for s in runs(dataset, r)]
    names += [f"{kind}_s{seed}" for kind in ("plain", "aug") for seed in SEEDS[dataset]]
    chosen = np.all([clean.correct(f"clean|{name}") for name in names], axis=0)
    holds = []
    for a in SINGLE_ATTACKS:
        for s in SEEDS[dataset]:
            first, second = (p.lead(runs(dataset, r), (a,), "aug", (s,))[chosen] for r in ("sgd", "aug"))
            holds.append(reverses(ranking_interval(first), ranking_interval(second)))
    print(f"{chosen.sum()} images are classified correctly by all surrogates and ensembles; "
          f"reversal on them for every seed and attack: {all(holds)}")


if __name__ == "__main__":
    data = {dataset: Predictions(f"{dataset}_single") for dataset in TITLES}
    for dataset, kind, recipes in PARTS:
        change_table(data[dataset], kind, recipes)
    text_numbers(data["imagenet100"], Predictions("imagenet100_single_crop_colour_first_run"))
    mean_over_both(data["imagenet100"], "colour")
    without_clean_mistakes(data["imagenet100"])
    text_numbers(data["food101"])
    mean_over_both(data["food101"], "aug")
    without_clean_mistakes(data["food101"])
