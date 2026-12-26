"""Table B3 and the text on DI-TI-MI and SGM with single surrogates, on attack strength and on white-box attacks."""
import numpy as np

from common import (NAMES, SEEDS, SINGLE_ATTACKS, TITLES, Predictions, interval, largest_and_smallest, number,
                    print_table, ranking_interval, reverses, runs, with_interval)

RECIPES = ("sgd", "aug")
STRENGTHS = {"imagenet100": [(4, 10), (10, 10), (10, 50), (16, 10)],
             "food101": [(4, 10), (4, 50), (10, 10), (10, 50), (16, 10), (16, 50)]}


def result(p, recipe, kind, attacks, seeds=None):
    """Accuracy of plain, gap to another type and interval of the gap."""
    surrogates = runs(p.dataset, recipe)
    plain = p.accuracy(surrogates, attacks, "plain", seeds)
    return (plain, p.accuracy(surrogates, attacks, kind, seeds) - plain,
            ranking_interval(p.lead(surrogates, attacks, kind, seeds)))


def interactions(p, attack, seed):
    """Interaction of the modified augmentation, on average and for each of its three runs."""
    def gap(surrogates):
        return p.accuracy(surrogates, (attack,), "aug", (seed,)) - p.accuracy(surrogates, (attack,), "plain", (seed,))
    base = gap(runs(p.dataset, "sgd"))
    return base - gap(runs(p.dataset, "aug")), [base - gap([run]) for run in runs(p.dataset, "aug")]


def reversal(p, attacks, kind="aug", seeds=None):
    return reverses(*(result(p, recipe, kind, attacks, seeds)[2] for recipe in RECIPES))


def every_run_reverses(p, attacks):
    def leads(run, attack, seed):
        return p.accuracy([run], (attack,), "aug", (seed,)) > p.accuracy([run], (attack,), "plain", (seed,))
    return all(leads(run, a, s) == (recipe == "sgd") for recipe in RECIPES for run in runs(p.dataset, recipe)
               for a in attacks for s in SEEDS[p.dataset])


def stronger_and_weaker(dataset):
    rows, others, holds = [], [], []
    for eps, steps in STRENGTHS[dataset]:
        p = Predictions(f"{dataset}_single" + ("" if (eps, steps) == (10, 10) else f"_eps{eps}_steps{steps}"))
        row = [TITLES[dataset], f"{eps}/255", str(steps)]
        for recipe in RECIPES:
            plain, gap, bounds = result(p, recipe, "aug", SINGLE_ATTACKS)
            row += [number(plain), with_interval(gap, bounds)]
        rows.append(row)
        holds.append(reversal(p, SINGLE_ATTACKS) and every_run_reverses(p, SINGLE_ATTACKS)
                     and all(reversal(p, (a,), seeds=(s,)) for a in SINGLE_ATTACKS for s in SEEDS[dataset]))
        if (eps, steps) != (10, 10):
            cases = [interactions(p, a, s) for a in SINGLE_ATTACKS for s in SEEDS[dataset]]
            others += [mean for mean, _ in cases]
            holds.append(all(value > 0 for _, single in cases for value in single))
    print_table(f"TABLE B3, {TITLES[dataset]} (left: SGD recipe, right: modified augmentation)",
                ["Dataset", "Budget", "Steps", "Plain", "Gap", "Plain", "Gap"], rows, (14, 9, 7, 7, 24, 7, 24))
    print(f"\nTEXT, {TITLES[dataset]}")
    print(f"interaction at the other strengths: {largest_and_smallest(others)} points; ranking reverses for every "
          f"seed, attack and run, and the interaction is positive in every run: {all(holds)}")


def other_attacks(dataset):
    p = Predictions(f"{dataset}_single_ditimi_sgm")
    for attack in ("DI-TI-MI", "SGM"):
        cases = {s: interactions(p, attack, s) for s in SEEDS[dataset]}
        means = ", ".join(f"seed {s} {number(mean, True)}" for s, (mean, _) in cases.items())
        positive = all(value > 0 for _, single in cases.values() for value in single)
        print(f"{attack}: interaction {means}, positive in every run: {positive}; ranking of plain and aug-only "
              f"reverses for each seed: {all(reversal(p, (attack,), seeds=(s,)) for s in cases)}")
        lead = p.lead(runs(dataset, "aug"), (attack,), "aug_ls")
        print(f"{attack}, modified augmentation, aug+LS minus plain: "
              f"{with_interval(lead.mean(), interval(lead, 97.5))}, ranking reverses: "
              f"{reversal(p, (attack,), 'aug_ls')}")


def white_box(dataset):
    for eps in (1, 2, 10):
        p = Predictions(f"{dataset}_white_box_eps{eps}")
        accuracy = {kind: np.mean([100 * p.correct(f"{kind}_s{s}|PGD-on-vote|{kind}_s{s}").mean()
                                   for s in SEEDS[dataset]]) for kind in ("plain", "aug", "aug_ls")}
        print(f"white box, {eps}/255: " + ", ".join(f"{NAMES[k]} {number(v)}" for k, v in accuracy.items()))


if __name__ == "__main__":
    for name in TITLES:
        stronger_and_weaker(name)
        other_attacks(name)
        white_box(name)
