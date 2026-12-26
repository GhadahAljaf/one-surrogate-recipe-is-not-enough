"""Search for CINIC-10 training images that show the same photograph as a CIFAR-10 image.

For every image, candidates in the other dataset are the ten nearest images by 16x16 grey thumbnails and the five
nearest by 8x8 colour thumbnails (cosine similarity after removing the mean). The score of a pair is the highest Pearson
correlation of the two 32x32 colour images over shifts of up to two pixels. The search between the test and the training
images of CIFAR-10 serves as a reference, because its share of near-duplicates is known.

    python cifar10/near_duplicates.py --cinic_root data/cinic10 --cinic_cache data/cinic50k.npz \
        --cifar_root released_code/data/cifar10 --out_dir results/near_duplicates

Output: near_duplicates.json with the best score and match of every image, and one picture per search with random pairs
from each score band (the image on top, its best match below) for visual inspection. Runs on the CPU.
"""
import argparse
import json
import os
import pickle

import numpy as np

import cinic10

THRESHOLDS = (0.98, 0.95, 0.92, 0.90, 0.88, 0.85, 0.80)
MAX_SHIFT = 2


def load_cifar10(cifar_root):
    """Training and test images (n x 32 x 32 x 3) of CIFAR-10."""
    def read(name):
        with open(os.path.join(cifar_root, "cifar-10-batches-py", name), "rb") as f:
            return pickle.load(f, encoding="bytes")[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return np.concatenate([read(f"data_batch_{i}") for i in range(1, 6)]), read("test_batch")


def grey_thumbnails(images):
    x = images.astype(np.float32).mean(3).reshape(-1, 16, 2, 16, 2).mean((2, 4)).reshape(len(images), -1)
    x -= x.mean(1, keepdims=True)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)


def colour_thumbnails(images):
    x = images.astype(np.float32).reshape(-1, 8, 4, 8, 4, 3).mean((2, 4))
    x -= x.mean((1, 2), keepdims=True)
    x = x.reshape(len(images), -1)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)


def nearest(queries, gallery, k, block=2000):
    """Indices of the k most similar gallery images for every query image."""
    found = np.empty((len(queries), k), np.int64)
    for i in range(0, len(queries), block):
        similarity = queries[i:i + block] @ gallery.T
        found[i:i + block] = np.argpartition(-similarity, k, axis=1)[:, :k]
    return found


def best_correlation(a, b):
    """Highest Pearson correlation of each pair of images over all shifts; only the overlapping region counts."""
    best = np.full(len(a), -1.0, np.float32)
    for dy in range(-MAX_SHIFT, MAX_SHIFT + 1):
        for dx in range(-MAX_SHIFT, MAX_SHIFT + 1):
            x = a[:, max(dy, 0):32 + min(dy, 0), max(dx, 0):32 + min(dx, 0)].reshape(len(a), -1)
            y = b[:, max(-dy, 0):32 + min(-dy, 0), max(-dx, 0):32 + min(-dx, 0)].reshape(len(b), -1)
            x = x - x.mean(1, keepdims=True)
            y = y - y.mean(1, keepdims=True)
            r = (x * y).sum(1) / (np.sqrt((x * x).sum(1) * (y * y).sum(1)) + 1e-6)
            best = np.maximum(best, r)
    return best


def search(queries, gallery, block=20000):
    """Best score and best match in the gallery for every query image."""
    candidates = np.concatenate([nearest(grey_thumbnails(queries), grey_thumbnails(gallery), 10),
                                 nearest(colour_thumbnails(queries), colour_thumbnails(gallery), 5)], axis=1)
    q, g = np.repeat(np.arange(len(queries)), candidates.shape[1]), candidates.reshape(-1)
    score = np.concatenate([best_correlation(queries[q[i:i + block]].astype(np.float32),
                                             gallery[g[i:i + block]].astype(np.float32))
                            for i in range(0, len(q), block)]).reshape(len(queries), -1)
    column = score.argmax(1)
    rows = np.arange(len(queries))
    return score[rows, column], candidates[rows, column]


def save_examples(path, queries, gallery, score, match, per_band=24):
    from PIL import Image
    rng = np.random.default_rng(0)
    rows = []
    for high, low in zip((1.01,) + THRESHOLDS, THRESHOLDS):
        inside = np.where((score >= low) & (score < high))[0]
        chosen = rng.choice(inside, min(per_band, len(inside)), replace=False) if len(inside) else []
        pairs = [np.concatenate([queries[i], gallery[match[i]]]) for i in chosen]
        pairs += [np.full((64, 32, 3), 255, np.uint8)] * (per_band - len(pairs))
        rows += [np.concatenate(pairs, axis=1), np.full((6, 32 * per_band, 3), 255, np.uint8)]
    picture = Image.fromarray(np.concatenate(rows))
    picture.resize((2 * picture.width, 2 * picture.height), Image.NEAREST).save(path)


def main():
    parser = argparse.ArgumentParser(description="Search for near-duplicates between CINIC-10 and CIFAR-10.")
    parser.add_argument("--cinic_root", required=True, help="folder of CINIC-10 that contains train/<class>/")
    parser.add_argument("--cinic_cache", help="file with the selected CINIC-10 images (train_surrogate.py)")
    parser.add_argument("--cifar_root", required=True, help="folder that contains cifar-10-batches-py")
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    cinic, _ = cinic10.load_images(args.cinic_root, args.cinic_cache)
    train, test = load_cifar10(args.cifar_root)
    os.makedirs(args.out_dir, exist_ok=True)
    results = {}
    for name, queries, gallery in (("cinic10_in_cifar10_train", cinic, train), ("cinic10_in_cifar10_test", cinic, test),
                                   ("cifar10_test_in_cifar10_train", test, train)):
        score, match = search(queries, gallery)
        counts = {str(t): int((score >= t).sum()) for t in THRESHOLDS}
        results[name] = {"images_at_or_above": counts, "score": [round(float(s), 4) for s in score],
                         "match": match.tolist()}
        save_examples(os.path.join(args.out_dir, f"{name}.png"), queries, gallery, score, match)
        print(name, counts, flush=True)
    with open(os.path.join(args.out_dir, "near_duplicates.json"), "w") as f:
        json.dump(results, f)


if __name__ == "__main__":
    main()
