"""Table 4 and the text on achromatic and chromatic attacks, input gradients and greyscale images."""
import numpy as np

from common import (NAMES, SEEDS, SINGLE_ATTACKS, TITLES, Predictions, interval, largest_and_smallest, number,
                    percentiles, print_table, ranking_interval, resampled_accuracy, reverses, runs, with_interval)
from interactions import Comparisons, interaction, overall

TYPES = {"imagenet100": ("aug", "aug_ls", "colour"), "food101": ("aug", "aug_ls")}
RECIPES = ("sgd", "colour")
VERSIONS = {"Unrestricted": "", "Achromatic": "-achromatic", "Chromatic": "-chromatic"}
FAMILY = 100 - 5 / 4                                                     # four combinations of seed and attack


def attacks(version):
    return tuple(a + VERSIONS[version] for a in SINGLE_ATTACKS)


class Results:
    def __init__(self, dataset, skip=0):
        self.dataset, self.types = dataset, TYPES[dataset]
        self.unrestricted = Predictions(f"{dataset}_single", skip=skip)
        self.restricted = Predictions(f"{dataset}_single_achromatic_chromatic", skip=skip)
        self.first_run = (Predictions("imagenet100_single_crop_colour_first_run", skip=skip)
                          if dataset == "imagenet100" else self.unrestricted)

    def runs(self, recipe):
        return runs(self.dataset, recipe)

    def source(self, version, recipe="sgd", kind="aug"):
        """On ImageNet-100, aug+LS was tested on the unrestricted images of the first run only (single_changes.py)."""
        if version != "Unrestricted":
            return self.restricted
        return self.first_run if (recipe, kind) == ("colour", "aug_ls") else self.unrestricted

    def accuracy(self, version, recipe, kind, compared=None, seeds=None):
        return self.source(version, recipe, compared or kind).accuracy(self.runs(recipe), attacks(version), kind, seeds)

    def gap(self, version, recipe, kind, seeds=None):
        return self.accuracy(version, recipe, kind, None, seeds) - self.accuracy(version, recipe, "plain", kind, seeds)

    def bounds(self, version, recipe, kind):
        p = self.source(version, recipe, kind)
        return ranking_interval(p.lead(self.runs(recipe), attacks(version), kind))

    def ranking_reverses(self, version, kind):
        return reverses(*(self.bounds(version, recipe, kind) for recipe in RECIPES))


def table_4(results):
    rows = []
    for r in results:
        rows.append([TITLES[r.dataset]])
        for version in VERSIONS:
            for kind in r.types:
                row = [version if kind == "aug" else "", NAMES[kind]]
                for recipe in RECIPES:
                    row += [number(r.accuracy(version, recipe, "plain", kind)),
                            number(r.accuracy(version, recipe, kind)),
                            with_interval(r.gap(version, recipe, kind), r.bounds(version, recipe, kind))]
                rows.append(row)
    print_table("TABLE 4 (left: SGD recipe, right: colour augmentation)",
                ["Attack", "Ensemble"] + ["Plain", "Other", "Gap"] * 2, rows, (14, 13, 7, 7, 24, 7, 7, 24))


def smaller_than_unrestricted(r, what="interaction", level=95.0):
    """Is a value smaller under achromatic than under unrestricted attacks, for every seed and attack?

    The value is the interaction or, with SGD-recipe surrogates, the aug-only lead or the aug-only accuracy. Returns the
    number of the four combinations in which the interval and every single run agree.
    """
    def values(version, recipe):                                                           # [case, run, image]
        p = r.source(version)
        if what == "accuracy":
            return np.array([[p.correct(f"{run}|{a}{VERSIONS[version]}|aug_s{seed}") * 100.0 for run in r.runs(recipe)]
                             for seed in SEEDS[r.dataset] for a in SINGLE_ATTACKS])
        return np.array([[p.lead([run], (a + VERSIONS[version],), "aug", (seed,)) for run in r.runs(recipe)]
                         for seed in SEEDS[r.dataset] for a in SINGLE_ATTACKS])

    difference = values("Achromatic", "sgd") - values("Unrestricted", "sgd")
    if what == "interaction":
        changed = values("Achromatic", "colour") - values("Unrestricted", "colour")
        difference = difference.mean(1, keepdims=True) - changed
    upper = [percentiles(draws, level)[1] for draws in resampled_accuracy(difference.mean(1)) / 100]
    return sum(high < 0 and (case.mean(1) < 0).all() for high, case in zip(upper, difference))


def predictions(dataset, skip=0):
    """The predictions for colour augmentation in the surrogates and the plain and aug-only ensembles."""
    r = Results(dataset, skip)
    comparisons = Comparisons(r.restricted)
    cases = {v: comparisons.all_cases(interaction("colour"), attacks(v), level=level)
             for v, level in (("Achromatic", 95), ("Chromatic", FAMILY))}
    held = {
        "interaction under achromatic attacks": overall(cases["Achromatic"].values()) == "supported",
        "ranking reverses under achromatic attacks": r.ranking_reverses("Achromatic", "aug"),
        "aug-only leads under chromatic attacks with both recipes":
            all(r.bounds("Chromatic", recipe, "aug")[0] > 0 for recipe in RECIPES),
        "interaction under chromatic attacks": overall(cases["Chromatic"].values()) == "supported",
        "interaction smaller under achromatic than under unrestricted attacks":
            f"{smaller_than_unrestricted(r, level=FAMILY)} of 4"}
    if dataset == "food101":                                   # predicted after the ImageNet-100 results were known
        held["aug-only lead smaller under achromatic attacks, SGD recipe"] = \
            f"{smaller_than_unrestricted(r, 'lead')} of 4"
        held["aug-only accuracy lower under achromatic attacks, SGD recipe"] = \
            f"{smaller_than_unrestricted(r, 'accuracy', FAMILY)} of 4"
    return cases, held


def text_numbers(r):
    print(f"\nTEXT, {TITLES[r.dataset]}")
    fall = [r.gap("Unrestricted", "sgd", kind) - r.gap("Achromatic", "sgd", kind) for kind in r.types]
    print(f"SGD recipe: gaps smaller by {largest_and_smallest(fall)} points under achromatic attacks")
    print("SGD recipe, achromatic, aug-only minus plain: " + ", ".join(
        f"seed {s} {number(r.gap('Achromatic', 'sgd', 'aug', (s,)), True)}" for s in SEEDS[r.dataset]))
    for kind in ("plain", "aug"):
        change = r.accuracy("Achromatic", "sgd", kind) - r.accuracy("Unrestricted", "sgd", kind)
        images = [100 * np.mean([p.correct(f"{run}|{a}|{kind}_s{s}") for run in r.runs("sgd")
                                 for a in attacks(v) for s in SEEDS[r.dataset]], axis=0)
                  for v, p in (("Achromatic", r.restricted), ("Unrestricted", r.unrestricted))]
        print(f"SGD recipe, {NAMES[kind]}, achromatic minus unrestricted: "
              f"{with_interval(change, interval(images[0] - images[1]))}")
    for kind in r.types:
        print(f"ranking of plain and {NAMES[kind]} reverses: " + ", ".join(
            f"{v.lower()} {r.ranking_reverses(v, kind)}" for v in VERSIONS))
    cases, every_image = predictions(r.dataset)
    for version, c in cases.items():
        print(f"interaction, {version.lower()}: {largest_and_smallest([x['estimate'] for x in c.values()])} points, "
              f"positive in {sum(v > 0 for x in c.values() for v in x['runs'])} of 12 runs")
    other_images = predictions(r.dataset, skip=300)[1] if r.dataset == "imagenet100" else {}
    for name, holds in every_image.items():
        without = f", without the 300 images of the first test: {other_images[name]}" if other_images else ""
        print(f"prediction, {name}: {holds}{without}")


def measurements(r):
    clean = Predictions(f"{r.dataset}_clean").values
    labels, share = clean["labels"], lambda name: 100 * float(np.nanmean(clean[f"gradient|{name}"]))
    coloured, others = [], []
    recipes = ("sgd", "crop", "colour", "aug") + (
        ("ls", "aug_ls", "adamw_optimizer", "mixup", "mixup_one_label", "trivialaugment")
        if r.dataset == "imagenet100" else ("adamw",))
    for recipe in recipes:
        shares = [share(run.replace("single", "resnet34")) for run in r.runs(recipe)]
        (coloured if recipe in ("colour", "aug", "aug_ls", "adamw") else others).extend(shares)
    print(f"\nMEASUREMENTS, {TITLES[r.dataset]}\n"
          f"colour part of the input gradient (%), surrogates with colour augmentation "
          f"{largest_and_smallest(coloured)}, others {largest_and_smallest(others)}")
    print(f"prediction, smaller with colour augmentation than for the SGD recipe and the narrower crop: "
          f"{max(coloured[:3]) < min(others[:6])}")
    for kind in NAMES if r.dataset == "imagenet100" else ("plain",) + r.types:
        members = np.mean([share(f"{m}_{kind}_s{s}") for m in ("resnet18", "densenet121", "mobilenet_v2")
                           for s in SEEDS[r.dataset]])
        accuracy = [np.mean([100 * np.mean(clean[f"{images}|{kind}_s{s}"] == labels) for s in SEEDS[r.dataset]])
                    for images in ("clean", "greyscale")]
        print(f"{NAMES[kind]}: colour part of the members' gradients {number(members)}, accuracy "
              f"{number(accuracy[0])}, on greyscale images {number(accuracy[1])}")

    def averages(what, version):
        """Mean over images and runs for every recipe and attack."""
        return [np.mean([np.nanmean(r.restricted.values[f"{what}|{run}|{a}"].astype(float))
                         for run in r.runs(recipe)])
                for recipe in RECIPES for a in attacks(version)]

    for version in VERSIONS:                                   # for the unrestricted attacks measured on 256 images
        size, colour = averages("size", version), averages("colour", version)
        print(f"{version.lower()} perturbations: root mean square {largest_and_smallest(size)} / 255, "
              f"colour part {100 * min(colour):.2f} to {100 * max(colour):.2f}%")


if __name__ == "__main__":
    both = [Results(dataset) for dataset in TYPES]
    table_4(both)
    for results in both:
        text_numbers(results)
        measurements(results)
