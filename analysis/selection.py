"""Text on defender selection (ImageNet-100): does testing with two known surrogate recipes lead to a better choice of
ensemble against a held-out third recipe than testing with one?

Half of the images of each class are used to choose an ensemble and the other half to measure its regret, that is, the
points by which its accuracy lies below that of the best candidate. Accuracy is the lowest over PGD, MI-FGSM and CWA.
The bootstrap resamples both halves and repeats the choice in every sample.
"""
from itertools import combinations

import numpy as np

from common import SEEDS, TRIO_ATTACKS, Predictions, number, percentiles, print_table, runs, with_interval

CANDIDATES = ("plain", "aug", "ls", "aug_ls", "mixed_ppa", "mixed_pap", "mixed_app", "mixed_paa", "mixed_apa",
              "mixed_aap")
SETS = {"four ensemble types": 4, "with the six mixed ensembles": 10}                    # the first candidates
RECIPES = {"sgd": "SGD recipe", "adamw": "AdamW recipe", "trivialaugment": "TrivialAugment"}
RULES = ("mean of two scores", "lower of two scores", "worst case of two recipes")
RECIPE = np.repeat(np.arange(3), 3)                                                      # of the nine surrogate trios
FIRST, SECOND = np.array(list(combinations(range(9), 2))).T                              # all pairs of trios


def load():
    """Correct predictions: under attack [seed, candidate, trio, attack, image], clean [seed, candidate, image]."""
    attacked, clean = Predictions("imagenet100_trios"), Predictions("imagenet100_clean")
    trios = [trio for recipe in RECIPES for trio in runs("imagenet100", recipe, "trio")]
    under_attack = np.array([[[[attacked.correct(f"{t}|{a}|{c}_s{s}") for a in TRIO_ATTACKS] for t in trios]
                              for c in CANDIDATES] for s in SEEDS["imagenet100"]])
    on_clean = np.array([[clean.correct(f"clean|{c}_s{s}") for c in CANDIDATES] for s in SEEDS["imagenet100"]])
    return attacked.labels, under_attack, on_clean


def split(labels, seed):
    """Half of the images of each class for the choice, the other half for the evaluation."""
    rng, chosen = np.random.default_rng(seed), np.zeros(len(labels), bool)
    for c in np.unique(labels):
        images = np.flatnonzero(labels == c)
        chosen[rng.permutation(images)[:len(images) // 2]] = True
    return chosen, ~chosen


def count(correct, weight):
    """Number of correct images in every bootstrap sample; the counts are exact in single precision."""
    total = weight @ correct.reshape(-1, correct.shape[-1]).T.astype(np.float32)
    return total.astype(float).reshape(weight.shape[:1] + correct.shape[:-1])


def scores(under_attack, on_clean, weight):
    """What each rule maximises: [sample, seed, candidate, trio or pair of trios]."""
    accuracy = count(under_attack, weight).min(-1)
    survives = under_attack.all(3)
    first, second = accuracy[..., FIRST], accuracy[..., SECOND]
    return {"clean accuracy": count(on_clean, weight)[..., None], "one recipe": accuracy,
            "mean of two scores": first + second, "lower of two scores": np.minimum(first, second),
            "worst case of two recipes": count(survives[:, :, FIRST] & survives[:, :, SECOND], weight)}


def regret(accuracy, choice, images):
    """Points lost by every choice against every trio: [sample, seed, choice, trio]."""
    sample, seed = np.arange(len(accuracy))[:, None, None], np.arange(accuracy.shape[1])[:, None]
    return 100 / images * (accuracy.max(2)[:, :, None] - accuracy[sample, seed, choice])


def by_held_out(lost, tested):
    """Mean regret against the trios of every held-out recipe: [sample, seed, held-out recipe].

    `tested` names the trios behind a choice: one trio, one trio of each known recipe or two trios of one known recipe.
    """
    result = []
    for held_out in range(3):
        if tested == "one trio":
            counts = RECIPE != held_out
        else:
            known = (RECIPE[FIRST] != held_out) & (RECIPE[SECOND] != held_out)
            same = RECIPE[FIRST] == RECIPE[SECOND]
            counts = known & (same if tested == "two trios of one recipe" else ~same)
        result.append(lost[:, :, counts][..., RECIPE == held_out].mean((2, 3)))
    return np.stack(result, axis=2)


def image_weights(n, samples=10000, block=1000):
    """Weights of the images of both halves: first the images as they are, then the bootstrap samples."""
    yield np.ones((1, n), np.float32), np.ones((1, n), np.float32)
    first, second = (np.random.default_rng([0, half]) for half in range(2))
    for _ in range(0, samples, block):
        yield tuple(rng.multinomial(n, np.full(n, 1 / n), block).astype(np.float32) for rng in (first, second))


def differences(under_attack, on_clean, chosen, evaluated):
    """Regret after testing with one recipe minus regret after testing with two: {(set, rule, comparison): draws}.

    The first draw is the estimate. For equal effort, the single recipe is tested with two trios as well.
    """
    draws, images = {}, int(evaluated.sum())
    for choose, evaluate in image_weights(images):
        score = scores(under_attack[..., chosen], on_clean[..., chosen], choose)
        accuracy = count(under_attack[..., evaluated], evaluate).min(-1)
        for name, size in SETS.items():
            lost = {rule: regret(accuracy[:, :, :size], score[rule][:, :, :size].argmax(2), images)
                    for rule in ("one recipe", *RULES)}
            one = by_held_out(lost["one recipe"], "one trio")
            for rule in RULES:
                two = by_held_out(lost[rule], "one trio of each recipe")
                twice = by_held_out(lost[rule], "two trios of one recipe")
                draws.setdefault((name, rule, "one trio"), []).append(one - two)
                draws.setdefault((name, rule, "equal effort"), []).append(twice - two)
    return {key: np.concatenate(parts) for key, parts in draws.items()}


def mean_regrets(under_attack, on_clean, halves, size):
    """Regret of every rule and of the references for the images as they are."""
    chosen, evaluated = halves
    images, ones = int(evaluated.sum()), np.ones((1, int(evaluated.sum())), np.float32)
    score = scores(under_attack[..., chosen], on_clean[..., chosen], ones)
    accuracy = count(under_attack[..., evaluated], ones).min(-1)[:, :, :size]
    lost = {rule: regret(accuracy, s[:, :, :size].argmax(2), images) for rule, s in score.items()}
    at_random = regret(accuracy, np.tile(np.arange(size), (1, len(accuracy[0]), 1)), images)
    result = {"one recipe": by_held_out(lost["one recipe"], "one trio").mean()}
    result.update({rule: by_held_out(lost[rule], "one trio of each recipe").mean() for rule in RULES})
    other_trio = (RECIPE[:, None] == RECIPE) & ~np.eye(9, dtype=bool)
    result.update({"clean accuracy": lost["clean accuracy"].mean(), "random choice": at_random.mean(),
                   "attacker's own recipe": lost["one recipe"][:, :, other_trio].mean()})
    return result


def main():
    labels, under_attack, on_clean = load()
    halves = split(labels, 0)
    draws = differences(under_attack, on_clean, *halves)
    others = [mean_regrets(under_attack, on_clean, split(labels, 1000 + k), 4) for k in range(100)]
    for name, size in SETS.items():
        regrets = mean_regrets(under_attack, on_clean, halves, size)
        rows = [[rule, number(value)] + ([number(np.mean([x[rule] for x in others]))] if size == 4 else [])
                for rule, value in regrets.items()]
        print_table(f"REGRET (points), {name}", ["Chosen by", "Regret", "100 other splits"], rows, (28, 9, 18))
        for comparison, level in (("one trio", 95), ("equal effort", 100 - 5 / 6)):
            for rule in RULES:
                d = draws[name, rule, comparison]
                low, high = percentiles(d[1:].mean((1, 2)), level)
                verdict = "two recipes better" if low > 0 else "two recipes worse" if high < 0 else "undecided"
                print(f"{comparison}, one recipe minus {rule}: {with_interval(d[0].mean(), (low, high))}, {verdict}")
    d = draws["four ensemble types", RULES[0], "one trio"]
    for k, title in enumerate(RECIPES.values()):
        print(f"held out {title}, one recipe minus {RULES[0]}: "
              f"{with_interval(d[0, :, k].mean(), percentiles(d[1:, :, k].mean(1)))}")


if __name__ == "__main__":
    main()
