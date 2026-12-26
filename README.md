# One Surrogate Recipe Is Not Enough: How Surrogate Augmentation Can Reverse Robustness Rankings of Distributed Ensembles

This repository contains the source code and the stored predictions for the experiments of the paper "One Surrogate
Recipe Is Not Enough: How Surrogate Augmentation Can Reverse Robustness Rankings of Distributed Ensembles".

The defenders are voting ensembles of three models, each trained on its own part of the training images. The attacker
has no access to them and makes adversarial images with surrogate models. We compare ensembles trained with and
without colour augmentation (and with other changes) and ask how their ranking depends on the way the surrogates were
trained.

| Folder | Content |
|---|---|
| `imagenet_food/` | training, attacks and measurements on ImageNet-100 and Food-101 |
| `cifar10/` | our additions to the released code of Andreina et al. for the CIFAR-10 setting ([README](cifar10/README.md)) |
| `analysis/` | statistics behind the tables, Figure 2 and the numbers in the text |
| `predictions/` | stored predictions and measurements behind the results (22 MB) |
| `splits/` | training images of every ImageNet-100 model |

## Reproducing the tables

The analysis reads the files in `predictions/`. It needs NumPy (and Matplotlib for Figure 2) but no images, models
or GPU, and every script finishes within about a minute.

```bash
pip install numpy matplotlib
python analysis/main_results.py --figure figure2.pdf
```

| Script in `analysis/` | Output |
|---|---|
| `main_results.py` | Table 2, Table B1, Figure 2: surrogate trios trained with the SGD and the AdamW recipe |
| `single_changes.py` | Table 3: single changes of the surrogate recipe |
| `interactions.py` | Table B2: interactions with all runs and intervals |
| `colour_attacks.py` | Table 4: achromatic and chromatic attacks, input gradients, greyscale images |
| `other_attacks.py` | Table B3: attack strength; DI-TI-MI, SGM and white-box attacks |
| `voting.py` | ensembles against their members, two attacks per image |
| `selection.py` | choosing an ensemble with one or two surrogate recipes |
| `cifar10.py` | Tables 5 and B4, accuracy definitions, near-duplicates |
| `appendix_checks.py` | Table A1, clean-accuracy model, gradient alignment, mixed ensembles, training-data overlap |

Each script prints its tables in the order of the paper, followed by the numbers quoted in the text and some
further results. All bootstrap samples start from fixed seeds.

## Names

Ensembles and sets of surrogates have short names, which are also the names in `predictions/`.

| Name | Meaning |
|---|---|
| `plain_s2`, `ls_s2`, `aug_s2`, `aug_ls_s2`, `colour_s2` | ensemble of ResNet-18, DenseNet-121 and MobileNetV2, by training recipe and seed |
| `mixed_paa_s2` | ResNet-18 from `plain_s2`, DenseNet-121 and MobileNetV2 from `aug_ls_s2` |
| `single_colour_s1` | ResNet-34 surrogate, by training recipe and run |
| `trio_adamw_s1` | ResNet-34, EfficientNet-B0 and RegNet-Y-400MF surrogates trained with one recipe |

The recipes are defined in `imagenet_food/recipes.py`:

| Recipe | Paper | Difference from the SGD recipe |
|---|---|---|
| `sgd` (for ensemble members `plain`) | SGD recipe, plain | none |
| `adamw` | AdamW recipe | AdamW, modified augmentation and label smoothing |
| `adamw_optimizer` | AdamW settings | AdamW |
| `crop` | narrower crop | crop scale of 0.35 to 1 instead of 0.08 to 1 |
| `colour` | colour augmentation, colour-only | colour jitter and random greyscale |
| `aug` | modified augmentation, aug-only | `crop` and `colour` together |
| `ls` | label smoothing, LS-only | label smoothing of 0.1 |
| `aug_ls` | aug+LS | `aug` and `ls` together |
| `mixup`, `mixup_one_label` | Mixup and its control | mixed images with both labels or with one |
| `trivialaugment` | TrivialAugment | TrivialAugment after cropping and flipping |

## Data

**ImageNet-100** consists of every tenth class of ILSVRC-2012 in the order of the class identifiers
(`splits/imagenet100/classes.txt`). `--data_dir` is a folder with `train/<class>/` and `val/<class>/`. The files in
`splits/imagenet100/` list the training images of the three members, those of the surrogates and those for the overlap
test. Training uses these lists, so they do not have to be created again.

**Food-101** is used as distributed, and `--data_dir` is the folder `food-101`. The training images are divided
between the members and the surrogates by a fixed random seed. This command writes the lists:

```bash
python imagenet_food/make_splits.py --dataset food101 --data_dir data/food-101 --out_dir splits/food101
```

## Training and attacks

Install PyTorch (2.3 or later) with torchvision and Pillow, see `requirements.txt`. One call trains one model:

```bash
python imagenet_food/train.py --dataset imagenet100 --data_dir data/imagenet --arch resnet18 --recipe colour --seed 2 \
    --out_dir checkpoints/imagenet100
```

| Models | Recipes | Seeds |
|---|---|---|
| ImageNet-100 members | `plain`, `ls`, `aug`, `aug_ls`, `colour` | 2, 3 (and 1 for `plain`, used in the overlap test) |
| ImageNet-100 surrogates, three architectures | `sgd`, `adamw`, `trivialaugment` | 1 to 3 |
| ImageNet-100 surrogates, ResNet-34 | `adamw_optimizer`, `crop`, `colour`, `mixup`, `mixup_one_label` | 1 to 3 |
| ImageNet-100 surrogates, ResNet-34 | `ls`, `aug`, `aug_ls` | 2 to 4 (seed 1 of `aug` is the exploratory run) |
| ImageNet-100 surrogates, three architectures | `sgd` with `--part overlap100` | 1 |
| Food-101 members | `plain`, `aug`, `aug_ls` | 1, 2 |
| Food-101 surrogates, three architectures | `sgd`, `adamw` | 1 to 3 |
| Food-101 surrogates, ResNet-34 | `crop`, `colour`, `aug` | 1 to 3 |

One call attacks any number of surrogates and tests any number of ensembles. This one makes all adversarial images for
the ImageNet-100 part of Table 4:

```bash
python imagenet_food/run_attacks.py --dataset imagenet100 --data_dir data/imagenet --model_dir checkpoints/imagenet100 \
    --surrogates single_sgd_s1 single_sgd_s2 single_sgd_s3 single_colour_s1 single_colour_s2 single_colour_s3 \
    --attacks PGD MI-FGSM PGD-achromatic MI-FGSM-achromatic PGD-chromatic MI-FGSM-chromatic \
    --ensembles plain_s2 plain_s3 aug_s2 aug_s3 aug_ls_s2 aug_ls_s3 colour_s2 colour_s3 --out results/colour.npz
```

For Food-101, use `--dataset food101 --data_dir data/food-101 --model_dir checkpoints/food101`, the ensembles
`plain_s1 plain_s2 aug_s1 aug_s2 aug_ls_s1 aug_ls_s2` and another `--out`.

`analysis/colour_attacks.py` reads the unrestricted attacks from `<dataset>_single.npz` and the restricted ones from
`<dataset>_single_achromatic_chromatic.npz`. On ImageNet-100, it also reads
`imagenet100_single_crop_colour_first_run.npz` (see Reproducibility). To make Table 4 from new models, work in a copy of
this repository and save the output of the call above in `predictions/` under each of these names. The measurements that
the script prints after the table also need `<dataset>_clean.npz` from `clean_images.py`.

An interrupted run continues when the same command is run again. The scripts store hashes of the images and checkpoints
and stop if one of them has changed, so results of different models are not mixed.

The files in `predictions/` have the format of the output. `<dataset>` is `imagenet100` or `food101`:

| File | Attacks | Options |
|---|---|---|
| `<dataset>_trios` | `PGD MI-FGSM CWA` on the trios | |
| `<dataset>_trios_ditimi` | `DI-TI-MI` on the trios | also `--eps 4` on Food-101 |
| `<dataset>_single` | `PGD MI-FGSM` on the single surrogates | |
| `<dataset>_single_eps*_steps*` | `PGD MI-FGSM` on `sgd` and `aug` | `--eps 4`, `10` or `16` and `--steps 10` or `50` |
| `<dataset>_single_ditimi_sgm` | `DI-TI-MI SGM` on `sgd` and `aug` | |
| `<dataset>_white_box_eps*` | `PGD-on-vote`, with each ensemble as its own surrogate | `--eps 1`, `2` or `10` |
| `<dataset>_single_achromatic_chromatic` | the four restricted attacks on `sgd`, `colour` and `aug`; for `PGD MI-FGSM` only the perturbation size, on 256 images | |
| `<dataset>_clean` | none, written by `clean_images.py` | |
| `imagenet100_alignment` | none, written by `gradient_alignment.py` | |
| `imagenet100_overlap` | `PGD MI-FGSM CWA`, written by `training_overlap.py` | |


## Reproducibility

- The stored predictions reproduce every table. Training the models again gives slightly different numbers, because
  GPU training is not deterministic. The number of loader workers (`--workers`) also changes the random augmentation.
  On ImageNet-100, we used two for the surrogates and four for the members, with `--evaluate_every 5`. On Food-101, we
  used two, and three for the `crop` and `colour` surrogates.
- On ImageNet-100, the `sgd` and `adamw` surrogates, the first `adamw_optimizer` run and the ensemble of the overlap
  test were trained without a fixed seed, and their numbers only count the runs. The runs of `ls`, `aug`, `aug_ls` and
  the other `adamw_optimizer` runs drew the order of the images from another random generator than `train.py` does
  now, so the same seed gives another order.
- On ImageNet-100, the attacks with the `crop` and `colour` surrogates were run twice, because the adversarial images
  of the first run were not kept when the colour-only ensembles were added. `imagenet100_single_crop_colour_first_run`
  has the first run. It is used where the paper reports aug+LS or LS-only ensembles under these surrogates.
- This repository is a tidied version of the code that we ran. We compared the two versions on a CPU with small
  artificial images. Training gave identical weights, and the attacks gave identical images and predictions. The
  comparison did not cover GPU runs or mixed precision.

## Other code

The CIFAR-10 experiments need the released code of two papers, which is not included here. `cifar10/README.md` names
the repositories and the commits that we used.
