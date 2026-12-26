"""Text on voting: ensembles against their own members, rankings of single members and two attacks per image."""
from itertools import combinations, product

import numpy as np

from common import (MEMBERS, SEEDS, SINGLE_ATTACKS, TITLES, TRIO_ATTACKS, Predictions, image_counts, interval,
                    largest_and_smallest, number, percentiles, reverses, runs, with_interval)

TYPES = {"imagenet100": ("plain", "ls", "aug", "aug_ls"), "food101": ("plain", "aug_ls")}
RECIPES = {"imagenet100": ("sgd", "adamw", "trivialaugment"), "food101": ("sgd", "adamw")}


def resampled_shares(share, samples=10000, block=1000):
    """Mean of every row of `share` [row, image] in every bootstrap sample of the images: [row, sample]."""
    counts = image_counts(share.shape[1], samples)
    return np.concatenate([share @ counts[k:k + block].T.astype(float) for k in range(0, samples, block)],
                          axis=1) / share.shape[1]


def against_members(p):
    """Is voting more accurate than the average member and than the best one? 95% intervals over images.

    The best member is chosen for each combination and seed, and again in every bootstrap sample.
    """
    over_average, over_best = [], []
    for kind, recipe in product(TYPES[p.dataset], RECIPES[p.dataset]):
        trios, average, best = runs(p.dataset, recipe, "trio"), [], []
        for s in SEEDS[p.dataset]:
            models = [f"{kind}_s{s}"] + [f"{m}_{kind}_s{s}" for m in MEMBERS]
            share = np.array([100 * np.mean([p.correct(f"{t}|{a}|{m}") for t in trios for a in TRIO_ATTACKS], axis=0)
                              for m in models])
            draws = resampled_shares(share)
            mean = share.mean(1)
            average.append((mean[0] - mean[1:].mean(), draws[0] - draws[1:].mean(0)))
            best.append((mean[0] - mean[1:].max(), draws[0] - draws[1:].max(0)))
        for results, target in ((average, over_average), (best, over_best)):
            target.append((np.mean([m for m, _ in results]), *percentiles(np.mean([d for _, d in results], axis=0))))
    above, below = (sum(bool(test(x)) for x in over_best) for test in (lambda x: x[1] > 0, lambda x: x[2] < 0))
    print(f"voting against the average of its members: {largest_and_smallest([x[0] for x in over_average])} points, "
          f"more accurate in {sum(x[1] > 0 for x in over_average)} of {len(over_average)} combinations")
    print(f"voting against the best member: more accurate in {above}, less accurate in {below}, undecided in "
          f"{len(over_best) - above - below}")


def lift_by_ensemble(p):
    """The voting lift of plain and aug+LS, and whether the larger one belongs to the ensemble that is ahead."""
    for recipe, ahead in (("sgd", "aug_ls"), ("adamw", "plain")):
        lifts = {kind: np.array([100 * (p.correct(f"{t}|{a}|{kind}_s{s}").mean()
                                        - np.mean([p.correct(f"{t}|{a}|{m}_{kind}_s{s}").mean() for m in MEMBERS]))
                                 for s in SEEDS[p.dataset] for a in TRIO_ATTACKS for t in runs(p.dataset, recipe, "trio")])
                 for kind in ("plain", "aug_ls")}
        other = "plain" if ahead == "aug_ls" else "aug_ls"
        print(f"voting lift, {recipe}: plain {number(lifts['plain'].mean())}, aug+LS {number(lifts['aug_ls'].mean())}, "
              f"larger for {ahead} in {np.sum(lifts[ahead] > lifts[other])} of {len(lifts[ahead])} "
              "combinations of seed, attack and run")


def member_rankings(p):
    """The gap between aug+LS and plain for pairs of members with the same architecture and seed."""
    trios = {recipe: runs(p.dataset, recipe, "trio") for recipe in ("sgd", "adamw")}
    leads = {recipe: p.lead(t, TRIO_ATTACKS, "aug_ls", members=MEMBERS) for recipe, t in trios.items()}
    for recipe, lead in leads.items():
        print(f"aug+LS minus plain, average pair of members, {recipe}: "
              f"{with_interval(lead.mean(), interval(lead, level=97.5))}")
    votes = {recipe: p.lead(t, TRIO_ATTACKS, "aug_ls") for recipe, t in trios.items()}
    added = (votes["sgd"] - votes["adamw"]) - (leads["sgd"] - leads["adamw"])
    print(f"voting enlarges the fall of the gap by {with_interval(added.mean(), interval(added), sign=False)}")
    reversed_pairs = 0
    for m, s in product(MEMBERS, SEEDS[p.dataset]):
        pair = [p.lead(t, TRIO_ATTACKS, "aug_ls", (s,), members=(m,)) for t in trios.values()]
        holds = reverses(*(interval(lead, level=97.5) for lead in pair))
        reversed_pairs += holds
        if not holds:
            gaps = " and ".join(number(lead.mean(), True) for lead in pair)
            print(f"no reversal for {m}, seed {s}: gap {gaps}")
    print(f"the ranking reverses for {reversed_pairs} of {len(MEMBERS) * len(SEEDS[p.dataset])} pairs")


def two_attacks(p):
    """aug-only minus plain when an image counts only if it survives the same attack from two single surrogates."""
    def gap(first, second, a, s):
        a_runs, b_runs = runs(p.dataset, first), runs(p.dataset, second)
        pairs = list(combinations(a_runs, 2) if first == second else product(a_runs, b_runs))
        both = {kind: np.mean([(p.correct(f"{x}|{a}|{kind}_s{s}") & p.correct(f"{y}|{a}|{kind}_s{s}")).mean()
                               for x, y in pairs]) for kind in ("plain", "aug")}
        return 100 * (both["aug"] - both["plain"])

    recipes = [("sgd", "sgd"), ("aug", "aug"), ("sgd", "aug")]
    if p.dataset == "imagenet100":
        recipes.append(("sgd", "trivialaugment"))
    for first, second in recipes:
        gaps = [gap(first, second, a, s) for a in SINGLE_ATTACKS for s in SEEDS[p.dataset]]
        print(f"two surrogates, {first} and {second}: aug-only minus plain {number(np.mean(gaps), True)}, "
              f"{number(min(gaps), True)} to {number(max(gaps), True)} for single seeds and attacks")


if __name__ == "__main__":
    for name, title in TITLES.items():
        print(f"\nTEXT, {title}")
        trios = Predictions(f"{name}_trios")
        against_members(trios)
        lift_by_ensemble(trios)
        member_rankings(trios)
        two_attacks(Predictions(f"{name}_single"))
