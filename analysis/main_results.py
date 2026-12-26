"""Table 2, Table B1 and the text on complete surrogate recipes; with --figure also Figure 2."""
import argparse

import numpy as np

from common import (NAMES, SEEDS, TITLES, TRIO_ATTACKS, Predictions, number, print_table, ranking_interval, reverses,
                    runs, with_interval)

RECIPES = {"sgd": "SGD recipe", "adamw": "AdamW recipe"}


def compare(p, surrogates, attacks, kind, seeds=None):
    """Accuracy of the plain ensembles and of another type, their gap and its interval."""
    plain, other = (p.accuracy(surrogates, attacks, k, seeds) for k in ("plain", kind))
    return plain, other, other - plain, ranking_interval(p.lead(surrogates, attacks, kind, seeds))


def survivors(p, surrogates, kind, seed):
    """Images that an ensemble classifies correctly under every attack from all given surrogates."""
    return np.all([p.correct(f"{s}|{a}|{kind}_s{seed}") for s in surrogates for a in TRIO_ATTACKS], axis=0)


def worst_case(p, surrogates, kind="aug_ls"):
    """The same as compare() for the accuracy over the worst attack for every image."""
    seeds = SEEDS[p.dataset]
    plain, other = (np.array([survivors(p, surrogates, k, s) for s in seeds]) for k in ("plain", kind))
    lead = 100 * (other.mean(0) - plain.mean(0))
    return 100 * plain.mean(), 100 * other.mean(), lead.mean(), ranking_interval(lead)


def cells(result):
    plain, other, gap, bounds = result
    return [number(plain), number(other), with_interval(gap, bounds)]


def line(kind, attack, results):
    """One line of Table 2: the cells of both recipes side by side."""
    return [kind, attack] + [cell for result in results for cell in cells(result)]


def recipe_table(dataset):
    p, diverse = Predictions(f"{dataset}_trios"), Predictions(f"{dataset}_trios_ditimi")
    trios = [runs(dataset, recipe, "trio") for recipe in RECIPES]
    rows = [line("aug+LS" if a == "PGD" else "", a, [compare(p, t, (a,), "aug_ls") for t in trios])
            for a in TRIO_ATTACKS]
    rows.append(line("", "Mean", [compare(p, t, TRIO_ATTACKS, "aug_ls") for t in trios]))
    rows.append(line("", "Worst case", [worst_case(p, t) for t in trios]))
    rows.append(line("", "DI-TI-MI", [compare(diverse, t, ("DI-TI-MI",), "aug_ls") for t in trios]))
    if dataset == "imagenet100":
        rows += [line(NAMES[k], "Mean", [compare(p, t, TRIO_ATTACKS, k) for t in trios])
                 for k in ("ls", "aug", "colour")]
    header = ["Ensemble", "Attack"] + ["Plain", "Other", "Gap"] * 2
    print_table(f"TABLE 2, {TITLES[dataset]} (left: SGD recipe, right: AdamW recipe)", header, rows,
                (13, 12, 7, 7, 24, 7, 7, 24))


def run_table(dataset):
    p, rows = Predictions(f"{dataset}_trios"), []
    for seed in SEEDS[dataset]:
        for k in range(3):
            row = [TITLES[dataset], str(seed), str(k + 1)]
            for recipe in RECIPES:
                trio = runs(dataset, recipe, "trio")[k]
                row += ["/".join(number(p.accuracy([trio], (a,), kind, (seed,))) for a in TRIO_ATTACKS)
                        for kind in ("plain", "aug_ls")]
            rows.append(row)
    print_table("TABLE B1 (PGD/MI-FGSM/CWA)", ["Dataset", "Seed", "Run", "SGD: plain", "SGD: aug+LS", "AdamW: plain",
                                               "AdamW: aug+LS"], rows, (14, 6, 5, 17, 17, 17, 17))


def text_numbers(dataset):
    p, seeds = Predictions(f"{dataset}_trios"), SEEDS[dataset]
    clean = Predictions(f"{dataset}_clean")
    trios = {recipe: runs(dataset, recipe, "trio") for recipe in RECIPES}
    print(f"\nTEXT, {TITLES[dataset]}")
    signs = [(p.accuracy([t], (a,), "aug_ls", (s,)) > p.accuracy([t], (a,), "plain", (s,))) == (recipe == "sgd")
             for recipe in RECIPES for t in trios[recipe] for a in TRIO_ATTACKS for s in seeds]
    print(f"aug+LS ahead under the SGD recipe and behind under the AdamW recipe: {sum(signs)} of {len(signs)}")
    for kind in ("plain", "aug_ls"):
        change = p.accuracy(trios["adamw"], TRIO_ATTACKS, kind) - p.accuracy(trios["sgd"], TRIO_ATTACKS, kind)
        accuracy = clean.share([f"clean|{kind}_s{s}" for s in seeds])
        print(f"{NAMES[kind]}: clean accuracy {number(accuracy)}, change with the recipe {number(change, True)}")
    print("worst case over both recipes, plain, aug+LS and gap: "
          + "  ".join(cells(worst_case(p, trios["sgd"] + trios["adamw"]))))
    if dataset == "imagenet100":
        gaps = [compare(p, t, TRIO_ATTACKS, "ls", (s,))[2] for t in trios.values() for s in seeds]
        print(f"largest gap between LS-only and plain for one seed and recipe: {number(max(gaps, key=abs), True)}")
        trivialaugment = runs(dataset, "trivialaugment", "trio")
        for kind in ("aug_ls", "aug"):
            _, _, gap, bounds = compare(p, trivialaugment, TRIO_ATTACKS, kind)
            print(f"TrivialAugment surrogates, {NAMES[kind]} minus plain: {with_interval(gap, bounds)}")
    else:
        weak = Predictions("food101_trios_ditimi_eps4")
        for recipe, title in RECIPES.items():
            _, _, gap, bounds = compare(weak, trios[recipe], ("DI-TI-MI",), "aug_ls")
            print(f"DI-TI-MI at 4/255, {title}: {with_interval(gap, bounds)}")
    trio_gaps = [ranking_interval(p.lead(t, TRIO_ATTACKS, "aug_ls")) for t in trios.values()]
    print(f"ranking of plain and aug+LS reverses: {reverses(*trio_gaps)}")


def figure(path):
    """The accuracies of Table B1: every point is one ensemble seed, one surrogate trio and one attack."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.axisbelow": True,
                         "legend.edgecolor": "#cccccc", "legend.framealpha": 0.9, "pdf.fonttype": 42,
                         "grid.color": "#b0b0b0", "grid.linewidth": 0.3})
    colours, markers = {"sgd": "#1f77b4", "adamw": "#ff7f0e"}, dict(zip(TRIO_ATTACKS, "os^"))
    fig, axes = plt.subplots(1, 2, figsize=(4.3, 2.42), sharey=True)
    fig.subplots_adjust(left=0.1, right=0.985, top=0.975, bottom=0.235, wspace=0.07)
    for ax, letter, dataset in zip(axes, "ab", TITLES):
        p = Predictions(f"{dataset}_trios")
        ax.plot([0, 60], [0, 60], color="black", lw=0.7, ls=(0, (4, 2)), zorder=1)
        for recipe, colour in colours.items():
            for attack, marker in markers.items():
                points = [[float(p.accuracy([trio], (attack,), kind, (seed,))) for kind in ("plain", "aug_ls")]
                          for seed in SEEDS[dataset] for trio in runs(dataset, recipe, "trio")]
                ax.plot(*zip(*points), ls="none", marker=marker, ms=4, color=colour, mec="white", mew=0.25, alpha=0.9,
                        zorder=3)
        ax.set(xlim=(0, 60), ylim=(0, 60), xticks=range(0, 61, 20), yticks=range(0, 61, 20), aspect="equal")
        ax.set_xlabel("Plain ensemble accuracy (%)", labelpad=1.5)
        ax.grid()
        ax.text(0.5, -0.235, f"({letter}) {TITLES[dataset]}", transform=ax.transAxes, ha="center", va="top",
                fontsize=9, family="cmr10")
    axes[0].set_ylabel("aug+LS ensemble accuracy (%)", labelpad=1.5)
    legends = ([(colours[r], "o", title) for r, title in RECIPES.items()],
               [("#555555", marker, attack) for attack, marker in markers.items()])
    for ax, entries in zip(axes, legends):
        handles = [Line2D([], [], ls="none", marker=m, ms=4, color=c, label=name) for c, m, name in entries]
        ax.legend(handles=handles, loc="upper left", fontsize=7, handletextpad=0, borderpad=0.3, borderaxespad=0.4,
                  labelspacing=0.25)
    fig.savefig(path, dpi=300)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", help="write Figure 2 to this file (.pdf or .png)")
    args = parser.parse_args()
    for name in TITLES:
        recipe_table(name)
        run_table(name)
        text_numbers(name)
    if args.figure:
        figure(args.figure)
