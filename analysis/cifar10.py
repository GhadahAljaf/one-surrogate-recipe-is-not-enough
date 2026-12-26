"""Table 5, Table B4 and the text on the CIFAR-10 setting of Andreina et al.

D_O names ensembles with members of different optimisers, D_A those with members of different architectures. The
surrogate trios are named by training images and recipe; those trained on CINIC-10 images were trained with two seeds.
"""
import json
import os
from itertools import product

import numpy as np

from common import PREDICTIONS, Predictions, largest_and_smallest, number, print_table, ranking_interval, with_interval

ATTACKS = ("MI-SAM", "MI-CWA", "MI-CSE")
TASKS = ("D_O", "D_A")
SOURCES = {"Released": ["released"],
           "CIFAR-10, SGD recipe": ["cifar10_sgd"],
           "CIFAR-10, AdamW recipe": ["cifar10_adamw"],
           "CINIC-10, SGD recipe": ["cinic10_sgd_s1", "cinic10_sgd_s2"],
           "CINIC-10, AdamW recipe": ["cinic10_adamw_s1", "cinic10_adamw_s2"]}
OWN = list(SOURCES)[:3]                                                                  # tested in all three rounds


class Ensemble:
    """The stored predictions of one ensemble (soft vote)."""

    def __init__(self, name):
        self.p = Predictions(f"cifar10_{name}")
        self.clean = self.p.correct("clean|ensemble")

    def correct(self, source, attack):
        return self.p.correct(f"{source}|{attack}|ensemble")

    def conditional(self, source, attack):
        """Robust accuracy as in the released code: over the images that are classified correctly before the attack."""
        return 100 * self.correct(source, attack)[self.clean].mean()

    def unchanged(self, source, attack):
        """Eq. 9 of Andreina et al.: the share of unchanged predictions over all test images."""
        return 100 * np.mean(self.p.values[f"{source}|{attack}|ensemble"] == self.p.values["clean|ensemble"])


def mean_over_attacks(measure, source):
    return np.mean([measure(source, attack) for attack in ATTACKS])


def by_attack(values):
    return "/".join(number(v) for v in values)


def rounds(plain):
    rows, detail = [], []
    robust = {(task, name): [mean_over_attacks(plain[task, r].conditional, SOURCES[name][0]) for r in range(3)]
              for task in TASKS for name in OWN}
    for name in OWN:
        rows.append([name] + [number(v) for task in TASKS for v in robust[task, name] + [np.mean(robust[task, name])]])
    print_table("TABLE 5, upper part: conditional robust accuracy (left: D_O, right: D_A)",
                ["Adversarial examples"] + ["Round 0", "1", "2", "Mean"] * 2, rows, (26,) + (9, 7, 7, 7) * 2)
    for (task, r), ensemble in plain.items():
        detail.append([f"{task}, round {r}", number(100 * ensemble.clean.mean())]
                      + [by_attack(ensemble.conditional(SOURCES[name][0], a) for a in ATTACKS) for name in OWN])
    print_table("TABLE B4, upper part (MI-SAM/MI-CWA/MI-CSE)", ["Ensemble", "Clean"] + OWN, detail, (15, 8, 22, 22, 22))
    more = [b - a for task in TASKS for a, b in zip(robust[task, OWN[1]], robust[task, OWN[2]])]
    print(f"\nthe AdamW recipe leaves {largest_and_smallest(more)} points more than the SGD recipe")
    for task in TASKS:
        first = plain[task, 0]
        definitions = [mean_over_attacks(m, "released") for m in (first.conditional, first.unchanged)]
        print(f"{task}, released examples: conditional robust accuracy {number(definitions[0])}, "
              f"Eq. 9 {number(definitions[1])}")
    higher = [mean_over_attacks(plain[task, 0].unchanged, SOURCES[name][0]) - robust[task, name][0]
              for task in TASKS for name in OWN[1:]]
    print(f"own surrogates: Eq. 9 is higher by {largest_and_smallest(higher)} points")


def lead(plain, other, sources, tasks):
    """aug+LS minus plain for every test image, averaged over tasks, trios and attacks."""
    return 100 * np.mean([other[task].correct(s, a).astype(float) - plain[task, 0].correct(s, a)
                          for task in tasks for s in sources for a in ATTACKS], axis=0)


def rankings(plain, other):
    rows = []
    for name, sources in SOURCES.items():
        row = [name]
        for task in TASKS:
            row += [number(100 * np.mean([ensemble.correct(s, a).mean() for s in sources for a in ATTACKS]))
                    for ensemble in (plain[task, 0], other[task])]
            gap = lead(plain, other, sources, [task])
            row.append(with_interval(gap.mean(), ranking_interval(gap)))
        rows.append(row)
    print_table("TABLE 5, lower part: accuracy over all images (left: D_O, right: D_A)",
                ["Adversarial examples"] + ["Plain", "aug+LS", "Gap"] * 2, rows, (26, 7, 8, 24, 7, 8, 24))

    ensembles = [e for task in TASKS for e in (plain[task, 0], other[task])]
    rows = [["None (clean images)"] + [number(100 * e.clean.mean()) for e in ensembles]]
    rows += [[s] + [by_attack(100 * e.correct(s, a).mean() for a in ATTACKS) for e in ensembles]
             for sources in SOURCES.values() for s in sources]
    print_table("TABLE B4, lower part (MI-SAM/MI-CWA/MI-CSE)",
                ["Surrogates", "D_O, plain", "D_O, aug+LS", "D_A, plain", "D_A, aug+LS"], rows, (22, 18, 18, 18, 18))

    print()
    gaps = {name: lead(plain, other, sources, TASKS) for name, sources in SOURCES.items()}
    for name, gap in gaps.items():
        print(f"aug+LS minus plain, both tasks, {name}: {with_interval(gap.mean(), ranking_interval(gap))}")
    for images in ("CINIC-10", "CIFAR-10"):
        fall = gaps[f"{images}, SGD recipe"].mean() - gaps[f"{images}, AdamW recipe"].mean()
        print(f"{images}: the change of recipe lowers the gap by {number(fall)} points")
        change = [100 * (np.mean([e.correct(s, a).mean() for e in group for s in SOURCES[f"{images}, AdamW recipe"] for a in ATTACKS])
                         - np.mean([e.correct(s, a).mean() for e in group for s in SOURCES[f"{images}, SGD recipe"] for a in ATTACKS]))
                  for group in ([plain[task, 0] for task in TASKS], [other[task] for task in TASKS])]
        print(f"    accuracy of plain {number(change[0], sign=True)}, of aug+LS {number(change[1], sign=True)} points")
    signs = []
    for name in list(SOURCES)[3:]:
        for source, task, a in product(SOURCES[name], TASKS, ATTACKS):
            gap = other[task].correct(source, a).mean() - plain[task, 0].correct(source, a).mean()
            signs.append((gap > 0) == ("SGD" in name))
    print(f"CINIC-10: sign as on average for {sum(signs)} of {len(signs)} combinations of task, trio and attack")
    for name in list(SOURCES)[3:]:
        gap = [other[task].conditional(s, a) - plain[task, 0].conditional(s, a)
               for s, task, a in product(SOURCES[name], TASKS, ATTACKS)]
        print(f"{name}: conditional robust accuracy, aug+LS minus plain {number(np.mean(gap), sign=True)} "
              f"({number(min(gap), sign=True)} to {number(max(gap), sign=True)})")


def near_duplicates(plain, other):
    """Results of cifar10/near_duplicates.py and the gaps without the test images that have a near-duplicate."""
    with open(os.path.join(PREDICTIONS, "cifar10_near_duplicates.json")) as f:
        found = json.load(f)
    score, match = (np.array(found["cinic10_in_cifar10_test"][key]) for key in ("score", "match"))
    keep = np.ones(10000, bool)
    keep[match[score >= 0.95]] = False
    print(f"\n{found['cinic10_in_cifar10_train']['images_at_or_above']['0.95']} CINIC-10 images match a CIFAR-10 "
          f"training image, {np.sum(~keep)} CIFAR-10 test images match a CINIC-10 image (score of at least 0.95)")
    gaps = [lead(plain, other, SOURCES[name], tasks) for name in list(SOURCES)[3:]
            for tasks in (TASKS, TASKS[:1], TASKS[1:])]
    change = [abs(gap[keep].mean() - gap.mean()) for gap in gaps]
    print(f"without these test images, the gaps under CINIC-10 surrogates change by at most {max(change):.2f} points")
    share = found["cifar10_test_in_cifar10_train"]["images_at_or_above"]["0.92"] / 100
    print(f"CIFAR-10 test images that match a training image with a score of at least 0.92: {number(share)}%")


def surrogate_accuracy():
    """Accuracy of the surrogates on the CIFAR-10 test images, as measured by cifar10/train_surrogate.py."""
    with open(os.path.join(PREDICTIONS, "cifar10_surrogate_accuracy.json")) as f:
        accuracy = json.load(f)
    print()
    for source in ("cifar10_sgd", "cifar10_adamw", "cinic10_sgd", "cinic10_adamw"):
        values = [v for name, v in accuracy.items() if source in name]
        print(f"surrogates {source}: {largest_and_smallest(values)}% on the CIFAR-10 test images")


if __name__ == "__main__":
    plain_ensembles = {(task, r): Ensemble(f"{task}_round{r}") for task in TASKS for r in range(3)}
    aug_ls_ensembles = {task: Ensemble(f"{task}_aug_ls_round0") for task in TASKS}
    rounds(plain_ensembles)
    rankings(plain_ensembles, aug_ls_ensembles)
    near_duplicates(plain_ensembles, aug_ls_ensembles)
    surrogate_accuracy()
