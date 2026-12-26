"""Shared by the analysis scripts: stored predictions, exact accuracies and bootstrap intervals.

The files in predictions/ have the format that run_attacks.py writes: one array of predicted classes for every
combination <surrogates>|<attack>|<model>. The names of surrogates and ensembles are explained in
imagenet_food/models.py. All bootstrap samples start from fixed seeds, so the intervals are reproduced exactly.
"""
import math
import os
from fractions import Fraction
from functools import lru_cache

import numpy as np

PREDICTIONS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "predictions")
TITLES = {"imagenet100": "ImageNet-100", "food101": "Food-101"}
SEEDS = {"imagenet100": (2, 3), "food101": (1, 2)}                     # of the ensembles
NAMES = {"plain": "plain", "ls": "LS-only", "aug": "aug-only", "aug_ls": "aug+LS", "colour": "colour-only"}
MEMBERS = ("resnet18", "densenet121", "mobilenet_v2")
SINGLE_ATTACKS, TRIO_ATTACKS = ("PGD", "MI-FGSM"), ("PGD", "MI-FGSM", "CWA")


def runs(dataset, recipe, kind="single"):
    """The three training runs of a recipe. On ImageNet-100, those of ls, aug and aug_ls have the seeds 2 to 4."""
    first = 2 if dataset == "imagenet100" and recipe in ("ls", "aug", "aug_ls") else 1
    return [f"{kind}_{recipe}_s{seed}" for seed in range(first, first + 3)]


class Predictions:
    """Predicted classes from one or more files with the same images; later files replace results of earlier ones."""

    def __init__(self, *names, skip=0):
        self.dataset, self.values = names[0].split("_")[0], {}
        for name in names:
            with np.load(os.path.join(PREDICTIONS, name + ".npz")) as f:
                new = {key: f[key] for key in f.files}
            if self.values and not np.array_equal(new["images"], self.values["images"]):
                raise SystemExit(f"{name} has other images than {names[0]}")
            self.values.update(new)
        self.values = {key: v[skip:] for key, v in self.values.items()}
        self.labels = self.values["labels"]

    def attack_results(self):
        """The keys <surrogates>|<attack>|<model>; the files also hold clean predictions and measurements."""
        return [key for key in self.values if key.count("|") == 2 and not key.startswith(("size|", "colour|"))]

    def correct(self, key):
        return self.values[key] == self.labels

    def share(self, keys):
        """Share of correct predictions in % over all images and keys, as an exact fraction."""
        return Fraction(100 * sum(int(self.correct(key).sum()) for key in keys), len(keys) * len(self.labels))

    def accuracy(self, surrogates, attacks, kind, seeds=None):
        """Mean accuracy of the ensembles of one type over runs, attacks and ensemble seeds."""
        seeds = seeds or SEEDS[self.dataset]
        return self.share([f"{s}|{a}|{kind}_s{seed}" for s in surrogates for a in attacks for seed in seeds])

    def lead(self, surrogates, attacks, kind, seeds=None, base="plain", members=None):
        """Points by which one type is ahead of another for every image, averaged like the accuracy.

        With `members`, single members are compared instead of the ensembles.
        """
        seeds = seeds or SEEDS[self.dataset]
        prefix = [f"{m}_" for m in members] if members else [""]
        difference = [self.correct(f"{s}|{a}|{m}{kind}_s{seed}").astype(float)
                      - self.correct(f"{s}|{a}|{m}{base}_s{seed}")
                      for seed in seeds for m in prefix for s in surrogates for a in attacks]
        return 100 * np.mean(difference, axis=0)


# ---------------------------------------------------------------------------------------------------------- bootstrap
@lru_cache(maxsize=2)
def image_counts(n, samples):
    """How often every image occurs in each bootstrap sample."""
    return np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=samples).astype(np.uint8)


def resampled_mean(values, samples=10000, block=1000):
    """Mean of `values`, which has one entry for every image, in every bootstrap sample.

    Double precision matters here: many percentiles lie exactly between two printed values.
    """
    counts = image_counts(len(values), samples)
    return np.concatenate([counts[k:k + block].astype(float) @ values for k in range(0, samples, block)]) / len(values)


def percentiles(draws, level=95.0):
    tail = (100 - level) / 2
    return np.percentile(draws, [tail, 100 - tail])


def interval(values, level=95.0, samples=10000):
    """Percentile interval of the mean of `values`."""
    return percentiles(resampled_mean(values, samples), level)


def ranking_interval(values):
    """The interval of a gap. Two of them hold jointly with at least 95% confidence."""
    return interval(values, level=97.5, samples=4000)


def reverses(first, second):
    """A ranking reverses if the intervals of both gaps exclude zero with opposite signs."""
    return (first[0] > 0 > second[1]) or (second[0] > 0 > first[1])


@lru_cache(maxsize=1)
def drawn_images(n, samples, block):
    """The image counts of the planned comparisons, which draw image numbers instead of multinomial counts."""
    rng = np.random.default_rng(0)
    return [np.array([np.bincount(drawn, minlength=n) for drawn in rng.integers(0, n, size=(block, n))], np.uint8)
            for _ in range(0, samples, block)]


def resampled_accuracy(correct, samples=10000, block=500):
    """Accuracy (%) of every row of `correct` [row, image] in every bootstrap sample of the images: [row, sample]."""
    n, correct = correct.shape[1], correct.astype(float)
    return np.concatenate([100 * (correct @ counts.T.astype(float)) / n
                           for counts in drawn_images(n, samples, block)], axis=1)


# ------------------------------------------------------------------------------------------------------------- output
def rounded(x):
    """One decimal, with halves rounded away from zero."""
    tenths = int(abs(Fraction(x).limit_denominator(10 ** 9)) * 10 + Fraction(1, 2))
    return math.copysign(tenths / 10, x) if tenths else 0.0


def number(x, sign=False):
    value = rounded(x)
    return f"{value:+.1f}" if sign and value else f"{value:.1f}"


def with_interval(x, bounds, sign=True):
    return f"{number(x, sign)} [{number(bounds[0], sign)}, {number(bounds[1], sign)}]"


def largest_and_smallest(values):
    """The range of the sizes of several numbers with the same sign."""
    ordered = sorted(values, key=abs)
    return f"{number(ordered[0])} to {number(ordered[-1])}"


def print_table(title, header, rows, widths):
    print(f"\n{title}\n" + "".join(f"{h:<{w}}" for h, w in zip(header, widths)))
    for row in rows:
        print("".join(f"{cell:<{w}}" for cell, w in zip(row, widths)).rstrip())
