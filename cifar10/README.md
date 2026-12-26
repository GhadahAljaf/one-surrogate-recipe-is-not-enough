# CIFAR-10 setting

These experiments repeat two settings of Andreina et al., *On the Robustness of Distributed Machine Learning against
Transfer Attacks* (AAAI 2025), and add our own surrogates. The ensembles are trained and evaluated with the released
code of that paper. The scripts in this folder prepare it, train the surrogates, make the adversarial images and store
the predictions. All commands start in the main folder of this repository.

## 1. Released code and data

```bash
git clone https://github.com/RUB-InfSec/distributed_learning_robustness.git released_code
git -C released_code checkout 330a1142b833c0341bff2caaeaead59e2f26b5e9
git clone https://github.com/huanranchen/AdversarialAttacks.git attack_code
git -C attack_code checkout dbac7e7e32844f440876b57e6c0d3bbb95040a80
unzip released_code/data/attacks.zip -d released_code/data/attacks
```

- `released_code/environment.yml` describes the environment. We used Python 3.11 with torch 2.2.1, torchvision 0.17.1,
  ray[tune] 2.9.3, numpy 1.26.4, pandas 2.2.1, pyarrow 15.0.1 and setuptools 68.2.2, and in addition tabulate,
  tensorboardX, ujson, orjson, grpcio and scipy.
- CIFAR-10 (`cifar-10-batches-py`) belongs in `released_code/data/cifar10`.
- CINIC-10 is needed only for the surrogates trained on CINIC-10 images. `--cinic_root` is the folder that contains
  `train/<class>/`.

## 2. Ensembles

```bash
python cifar10/prepare_released_code.py --repo released_code
cd released_code
TARGET_ROUNDS=0 python training_pipeline.py --task optimizer_diverse --node_counts 3 --rounds 0 \
    --gpus 0,1 --tasks_per_gpu 1 --verbose
```

`optimizer_diverse` is D_O in the paper and `architecture_diverse` is D_A. The released code draws the members of each
round at random after those of the earlier rounds. For round 2, set `TARGET_ROUNDS=2` and `--rounds 0,1,2`, which
draws all three rounds and trains only the last one. With `DRY_RUN=1` in front, the command only prints the members:

| Round | D_O: architecture, optimisers | D_A: optimiser, architectures |
|---|---|---|
| 0 | VGG-19 with SGD, Nesterov SGD, RMSprop | SGD with VGG-19, EfficientNet-B0, ResNeXt29-2x64d |
| 1 | RegNetX-200MF with momentum SGD, NAdam, RMSprop | momentum SGD with RegNetX-200MF, MobileNetV2, DenseNet-121 |
| 2 | SimpleDLA with Nesterov SGD, Rprop, ASGD | Nesterov SGD with SimpleDLA, PreActResNet-18, ResNeXt29-2x64d |

For the aug+LS ensembles, use a second clone, prepare it with `--aug_ls` and add `--output_file
optimizer_diverse_aug_ls` (or `architecture_diverse_aug_ls`) to the training command.

## 3. Surrogates and adversarial images

```bash
for arch in resnet34 efficientnet_b0 regnet_y_400mf; do
  python cifar10/train_surrogate.py --repo released_code --cifar_root released_code/data/cifar10 \
      --arch $arch --recipe sgd --seed 1 --out_dir checkpoints/cifar10
done
C=checkpoints/cifar10
python cifar10/craft_attacks.py --repo released_code --attack_repo attack_code \
    --cifar_root released_code/data/cifar10 --out_dir adversarial/cifar10_sgd \
    --models resnet34:$C/resnet34_cifar10_sgd_s1.pth,efficientnet_b0:$C/efficientnet_b0_cifar10_sgd_s1.pth,regnet_y_400mf:$C/regnet_y_400mf_cifar10_sgd_s1.pth
```

The other trios use `--recipe adamw`, and for CINIC-10 images `--images cinic10 --cinic_root data/cinic10` with the
seeds 1 and 2.

If the gradient of a surrogate has a norm of exactly zero for an image, the released attack divides by zero.
`craft_attacks.py` lets this surrogate contribute no step for the image in that iteration. We met this case only under
MI-CWA and MI-CSE with the two CINIC-10 trios trained with the SGD recipe, for 177 of the 10,000 images with seed 2
and for one image with seed 1. The stored predictions of seed 1 come from a run without this rule, in which that image
stayed unperturbed.

## 4. Predictions

```bash
python cifar10/evaluate.py --repo released_code --task optimizer_diverse --round 0 --out results/cifar10_D_O_round0 \
    --adversarial released=released_code/data/attacks cifar10_sgd=adversarial/cifar10_sgd
python cifar10/near_duplicates.py --cinic_root data/cinic10 --cifar_root released_code/data/cifar10 \
    --out_dir results/near_duplicates
```

The `.npz` output has the format of `predictions/cifar10_*.npz`, from which `analysis/cifar10.py` makes the tables.
