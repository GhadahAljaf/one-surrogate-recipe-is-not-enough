"""Table B2 and the text on the planned comparisons: how surrogate changes affect plain and other ensembles.

An interaction is the amount by which the gap between an ensemble type and plain falls when the surrogates are trained
with a changed recipe instead of the SGD recipe. The first interval resamples the test images. The second one also
draws three surrogate runs with replacement for every recipe. Runs with the same training seeds are drawn together: on
ImageNet-100 those of aug, ls and aug_ls, of the crop and colour surrogates, and of Mixup and its control, and on
Food-101 those of all recipes.
"""
import numpy as np

from common import (NAMES, SEEDS, SINGLE_ATTACKS, TITLES, Predictions, largest_and_smallest, number, percentiles,
                    print_table, resampled_accuracy, runs, with_interval)

TYPES = ("plain", "ls", "aug", "aug_ls")
TITLE = {"aug": "Modified augmentation", "trivialaugment": "TrivialAugment", "crop": "Narrower crop",
         "colour": "Colour augmentation"}
# planned comparisons with plain: change of the surrogate recipe and ensemble type
PLANNED = {"imagenet100": [("aug", "aug"), ("trivialaugment", "aug"), ("crop", "aug"), ("colour", "aug"),
                           ("colour", "colour")],
           "food101": [("aug", "aug"), ("crop", "aug"), ("colour", "aug")]}


def interaction(recipe, other="aug", base="plain"):
    return [(1, recipe, base), (-1, "sgd", base), (-1, recipe, other), (1, "sgd", other)]


def effect(recipe, kind, reference="sgd"):
    return [(1, recipe, kind), (-1, reference, kind)]


def minus(first, second):
    """The difference of two comparisons; terms that occur in both cancel out."""
    terms = {}
    for sign, comparison in ((1, first), (-1, second)):
        for factor, *cell in comparison:
            terms[tuple(cell)] = terms.get(tuple(cell), 0) + sign * factor
    return [(factor, *cell) for cell, factor in terms.items() if factor]


def run_weights(dataset, recipe, samples=10000):
    """Share of each of the three runs of a recipe in every bootstrap sample of the runs: [run, sample]."""
    rng = np.random.default_rng([0, 1])
    draws = [rng.integers(0, 3, size=(samples, 3)) for _ in range(3)]
    group = {"aug": 0, "ls": 0, "aug_ls": 0, "sgd": 1}.get(recipe, 2) if dataset == "imagenet100" else 0
    return np.stack([(draws[group] == k).mean(axis=1) for k in range(3)])


class Comparisons:
    def __init__(self, p):
        self.p, self.dataset = p, p.dataset
        keys = p.attack_results()
        self.draws = dict(zip(keys, resampled_accuracy(np.array([p.correct(key) for key in keys]))))

    def case(self, terms, attack, seed, sign=1, level=95.0, paired=False):
        """Estimate, both intervals, the values of the single runs and the verdict for one attack and ensemble seed.

        With `paired`, every run of the changed recipe is compared with the SGD-recipe run of the same number instead
        of with the mean of the three SGD-recipe runs.
        """
        cells = [(factor, recipe, [f"{r}|{attack}|{kind}_s{seed}" for r in runs(self.dataset, recipe)])
                 for factor, recipe, kind in terms]
        estimate = sum(factor * self.p.share(keys) for factor, _, keys in cells)
        images = sum(factor * np.mean([self.draws[key] for key in keys], axis=0) for factor, _, keys in cells)
        both = sum(factor * (np.array([self.draws[key] for key in keys]) * run_weights(self.dataset, recipe)).sum(0)
                   for factor, recipe, keys in cells)
        single = [sum(factor * self.p.share(keys if recipe == "sgd" and not paired else keys[k:k + 1])
                      for factor, recipe, keys in cells) for k in range(3)]
        low, high = percentiles(images, level)
        if low > 0 or high < 0:
            agrees = (low > 0) == (sign > 0)
            verdict = ("evidence against" if not agrees else "consistent support" if all(sign * v > 0 for v in single)
                       else "average effect with seed sensitivity")
        else:
            verdict = "inconclusive"
        return {"estimate": estimate, "images": (low, high), "runs_and_images": percentiles(both, level),
                "runs": single, "verdict": verdict}

    def all_cases(self, terms, attacks=SINGLE_ATTACKS, **options):
        return {(seed, a): self.case(terms, a, seed, **options) for seed in SEEDS[self.dataset] for a in attacks}


def overall(cases):
    """Verdict on a prediction from the verdicts of all planned combinations of ensemble, seed and attack."""
    verdicts = [case["verdict"] for case in cases]
    if all(v == "consistent support" for v in verdicts):
        return "supported"
    good = sum(v in ("consistent support", "average effect with seed sensitivity") for v in verdicts)
    return "partly supported" if 2 * good >= len(verdicts) and "evidence against" not in verdicts else "not supported"


def positive_runs(cases):
    return sum(v > 0 for case in cases.values() for v in case["runs"])


def table_b2(results):
    """Every ensemble seed with both intervals and the values of the three surrogate runs."""
    lines = []
    for dataset, changes in results.items():
        for (recipe, other), cases in changes.items():
            change = TITLE[recipe] if recipe == "trivialaugment" else TITLE[recipe].lower()
            lines.append([f"{TITLES[dataset]}, {change}, {NAMES[other]} ensembles"])
            for seed in SEEDS[dataset]:
                line = [str(seed)]
                for a in SINGLE_ATTACKS:
                    case = cases[seed, a]
                    low, high = case["runs_and_images"]
                    line += [with_interval(case["estimate"], case["images"], sign=False),
                             f"[{number(low)}, {number(high)}]", "/".join(number(v) for v in case["runs"])]
                lines.append(line)
    header = ["Seed"] + ["Interaction", "Runs, images", "Runs 1/2/3"] * 2
    print_table("TABLE B2 (left: PGD, right: MI-FGSM)", header, lines, (6, 22, 16, 18, 22, 16, 18))


def predictions(changes):
    for (recipe, other), cases in changes.items():
        print(f"{TITLE[recipe]}, {NAMES[other]} against plain: {largest_and_smallest(estimates(cases))} "
              f"points, positive in {positive_runs(cases)} of 12 runs, prediction {overall(cases.values())}")


def estimates(cases):
    return [case["estimate"] for case in cases.values()]


def text_both(c):
    for kind, sign in (("plain", 1), ("aug", -1)):
        values = estimates(c.all_cases(effect("aug", kind), sign=sign))
        print(f"modified augmentation in the surrogates changes the accuracy of {NAMES[kind]} by "
              f"{largest_and_smallest(values)} points ({'up' if values[0] > 0 else 'down'})")
    difference = c.all_cases(minus(interaction("colour"), interaction("crop")))
    print(f"the interaction of colour augmentation exceeds that of the narrower crop by "
          f"{largest_and_smallest(estimates(difference))} points, and does so in "
          f"{sum(v > 0 for case in difference.values() for v in case['runs'])} of 12 runs")


def text_imagenet100(c):
    text_both(c)
    print(f"interaction with label smoothing in both ensembles: "
          f"{largest_and_smallest(estimates(c.all_cases(interaction('aug', 'aug_ls', 'ls'))))} points")

    def change(kind, seed, a):
        """Accuracy under the exploratory run of the modified augmentation minus accuracy under the SGD recipe."""
        return (c.p.accuracy(["single_aug_s1"], (a,), kind, (seed,))
                - c.p.accuracy(runs(c.dataset, "sgd"), (a,), kind, (seed,)))

    exploratory = [change("plain", s, a) - change("aug", s, a) for s in SEEDS[c.dataset] for a in SINGLE_ATTACKS]
    print(f"exploratory run, not counted: {largest_and_smallest(exploratory)} points")
    for recipe, title in (("ls", "label smoothing"), ("mixup", "Mixup")):
        cases = [case for kind in TYPES for case in c.all_cases(effect(recipe, kind)).values()]
        print(f"{title} in the surrogates: accuracy higher by {largest_and_smallest([x['estimate'] for x in cases])} "
              f"points; prediction {overall(cases)}; "
              f"{sum(x['verdict'] == 'average effect with seed sensitivity' for x in cases)} combinations with a run "
              f"that points the other way")
    for a in SINGLE_ATTACKS:                                             # 16 comparisons, Bonferroni-corrected
        cases = [case for kind in TYPES
                 for case in c.all_cases(effect("mixup", kind, "mixup_one_label"), (a,), level=100 - 5 / 16).values()]
        print(f"Mixup against its control, {a}: consistent in "
              f"{sum(x['verdict'] == 'consistent support' for x in cases)} of {len(cases)} combinations")


def text_food101(c):
    text_both(c)
    for recipe in ("aug", "crop", "colour"):
        paired, planned = (c.all_cases(interaction(recipe), paired=q) for q in (True, False))
        changed = sum((p > 0) != (q > 0) for x, y in zip(paired.values(), planned.values())
                      for p, q in zip(x["runs"], y["runs"]))
        verdicts = [overall(x.values()) for x in (planned, paired)]
        print(f"runs paired by training seed, {TITLE[recipe]}: {changed} values change their sign, prediction "
              f"{verdicts[1]} (as planned: {verdicts[0]})")


if __name__ == "__main__":
    data = {dataset: Comparisons(Predictions(f"{dataset}_single")) for dataset in PLANNED}
    results = {dataset: {change: data[dataset].all_cases(interaction(*change)) for change in changes}
               for dataset, changes in PLANNED.items()}
    table_b2(results)
    for dataset, text in (("imagenet100", text_imagenet100), ("food101", text_food101)):
        print(f"\nTEXT, {TITLES[dataset]}")
        predictions(results[dataset])
        text(data[dataset])
