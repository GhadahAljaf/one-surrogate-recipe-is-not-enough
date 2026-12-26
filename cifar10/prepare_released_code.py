"""Prepare a clone of the released code of Andreina et al. (AAAI 2025) for our CIFAR-10 experiments.

The CIFAR-10 ensembles are trained and evaluated with the released code, which is not part of this repository:

    git clone https://github.com/RUB-InfSec/distributed_learning_robustness.git released_code
    git -C released_code checkout 330a1142b833c0341bff2caaeaead59e2f26b5e9
    python cifar10/prepare_released_code.py --repo released_code

Run this script once on a fresh clone. It makes the following changes:

  * Tuning keeps its limit of three hours per stage. The final training of 200 epochs may take up to 11 hours.
  * Rounds that are not listed in TARGET_ROUNDS are drawn but not trained, and finished members are skipped.
  * Finished tuning stages and, every ten epochs, the state of the final training are saved, so that an interrupted
    run can continue (resume_helpers.py).
  * Only with --aug_ls: the ensemble members are trained with the modified augmentation and label smoothing 0.1. The
    validation loss, which selects hyperparameters and checkpoints, stays the plain cross-entropy.

Model selection, tuning, optimisers and evaluation are those of the released code.
"""
import argparse
import os
import py_compile
import re
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
COMMIT = "330a1142b833c0341bff2caaeaead59e2f26b5e9"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(f"This part of the released code was not found exactly once:\n{old}")
    return text.replace(old, new)


def change_pipeline(text):
    """training_pipeline.py: skip a member after it has been drawn."""
    text = replace_once(text, "import train\n", "import train\nfrom resume_helpers import skip_reason\n")
    start = '                                try:\n                                    if flavor == "ensemble":'
    skip = ('                                reason = skip_reason(args, round, node_count, node_id, data_split)\n'
            '                                if reason:\n'
            '                                    print(f"SKIP ({reason}): round {round}, member {node_id}")\n'
            '                                    done = True\n'
            '                                    continue\n')
    return replace_once(text, start, skip + start)


def change_training(text):
    """train.py: time limit, saved tuning stages and saved final training."""
    text, n = re.subn(r"timedelta\(hours=\d+\)", "timedelta(hours=11 if final_training else 3)", text)
    if n != 1:
        raise SystemExit("The time limit was not found exactly once in train.py")
    text = replace_once(text, "from utils import nutils\n",
                        "from utils import nutils\n"
                        "from resume_helpers import cached_stage, resume_final_training, save_final_training\n")
    text = replace_once(text, "\ndef final_training(args, config):",
                        '\nmini_optim1 = cached_stage("OPTIM-1", mini_optim1)\n'
                        'mini_optim2 = cached_stage("OPTIM-2", mini_optim2)\n\n'
                        "\ndef final_training(args, config):")
    text = replace_once(text,
                        "    for epoch in range(0, params.epochs):  # loop over the dataset multiple times\n",
                        "    first_epoch, history = 0, None\n"
                        "    if final_training:\n"
                        "        first_epoch, history = resume_final_training(args, config, net, optimizer, scheduler)\n"
                        "    for epoch in range(first_epoch, params.epochs):  # loop over the dataset multiple times\n")
    report = ('                ray_train.report(\n'
              '                    {"loss": val_loss / val_steps, "accuracy": correct / total},\n'
              '                    checkpoint=checkpoint,\n'
              '                )\n'
              '        elif not final_training:\n')
    save = ('                save_final_training(args, config, net, optimizer, scheduler, epoch + 1,\n'
            '                                    {"loss": val_loss / val_steps, "accuracy": correct / total}, history)\n')
    return replace_once(text, report, report.replace("        elif not", save + "        elif not"))


def change_loss(text):
    """train.py: label smoothing on the training loss only."""
    text = replace_once(text, "    criterion = nn.CrossEntropyLoss()\n",
                        "    criterion = nn.CrossEntropyLoss()\n"
                        "    training_criterion = nn.CrossEntropyLoss(label_smoothing=0.1)\n")
    return replace_once(text, "            loss = criterion(outputs, labels)\n            loss.backward()\n",
                        "            loss = training_criterion(outputs, labels)\n            loss.backward()\n")


def change_augmentation(text):
    """utils/nutils.py: the modified augmentation (narrower crop range, colour jitter, random greyscale)."""
    return replace_once(text,
                        "                 transforms.RandomHorizontalFlip(),\n"
                        "                 transforms.RandomResizedCrop(size=(32, 32), antialias=True),\n",
                        "                 transforms.RandomResizedCrop(size=(32, 32), scale=(0.35, 1.0), antialias=True),\n"
                        "                 transforms.RandomHorizontalFlip(),\n"
                        "                 transforms.ColorJitter(0.4, 0.4, 0.4, 0.1),\n"
                        "                 transforms.RandomGrayscale(p=0.1),\n")


def main():
    parser = argparse.ArgumentParser(description="Prepare a clone of the released code for our CIFAR-10 experiments.")
    parser.add_argument("--repo", required=True, help="fresh clone of the released code at the commit named above")
    parser.add_argument("--aug_ls", action="store_true",
                        help="train the members with the modified augmentation and label smoothing")
    args = parser.parse_args()

    head = subprocess.run(["git", "-C", args.repo, "rev-parse", "HEAD"], capture_output=True, text=True)
    commit = head.stdout.strip()
    if commit != COMMIT:
        raise SystemExit(f"{args.repo} is at commit {commit or 'unknown'}, expected {COMMIT}")
    if os.path.exists(os.path.join(args.repo, "resume_helpers.py")):
        raise SystemExit(f"{args.repo} has already been prepared")

    changes = {"training_pipeline.py": [change_pipeline], "train.py": [change_training]}
    if args.aug_ls:
        changes["train.py"].append(change_loss)
        changes["utils/nutils.py"] = [change_augmentation]
    new = {}
    for name, functions in changes.items():
        with open(os.path.join(args.repo, name)) as f:
            text = f.read()
        for function in functions:
            text = function(text)
        new[name] = text
    for name, text in new.items():
        path = os.path.join(args.repo, name)
        with open(path, "w") as f:
            f.write(text)
        py_compile.compile(path, doraise=True)
        print("changed", path)
    shutil.copy(os.path.join(HERE, "resume_helpers.py"), args.repo)


if __name__ == "__main__":
    main()
