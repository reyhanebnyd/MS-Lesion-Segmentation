"""Evaluate a saved Keras U-Net on a test folder with one consistent method.

Reports, for thresholds 0.2 and 0.5: per-image mean metrics (notebook style),
per-image mean on lesion-containing images only, and pixel-pooled metrics.

Usage:
    python evaluate_test.py --model best_unet_model.h5 \
        --images path/to/Test-Input --masks path/to/Test-Mask
"""
import argparse
import glob
import os

import cv2
import numpy as np
import tensorflow as tf
from skimage.transform import resize

SIZE = (352, 352)


def load(image_dir, mask_dir):
    imgs = sorted(glob.glob(os.path.join(image_dir, "*.jpg")))
    masks = sorted(glob.glob(os.path.join(mask_dir, "*.png")))
    n = min(len(imgs), len(masks))
    print(f"{image_dir}: {len(imgs)} images, {len(masks)} masks")
    X, Y = [], []
    for i, m in zip(imgs[:n], masks[:n]):
        x = cv2.cvtColor(cv2.imread(i), cv2.COLOR_BGR2RGB)
        X.append(resize(x, SIZE, mode="constant", preserve_range=True) / 255.0)
        y = cv2.imread(m, cv2.IMREAD_GRAYSCALE)
        Y.append((resize(y, SIZE, mode="constant", preserve_range=True) > 0).astype(np.float32))
    return np.array(X, np.float32), np.array(Y)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="path to .h5 model")
    ap.add_argument("--images", required=True, help="folder of .jpg test images")
    ap.add_argument("--masks", required=True, help="folder of .png test masks")
    args = ap.parse_args()

    X, Y = load(args.images, args.masks)
    # compile=False: custom losses/metrics are not needed for inference.
    model = tf.keras.models.load_model(args.model, compile=False)
    P = model.predict(X, verbose=0)[..., 0]
    eps = 1e-7

    for t in (0.2, 0.5):
        p = (P > t).astype(float)
        tp = (p * Y).sum((1, 2))
        ps = p.sum((1, 2))
        ys = Y.sum((1, 2))
        empty = ys == 0
        print(f"\n== threshold {t}: {len(Y)} images, {int(empty.sum())} with empty mask")
        print(" per-image mean (all):      dice %.4f  prec %.4f  rec %.4f" % (
            np.mean((2 * tp + eps) / (ps + ys + eps)),
            np.mean(tp / (ps + eps)), np.mean(tp / (ys + eps))))
        k = ~empty
        print(" per-image mean (lesions):  dice %.4f  prec %.4f  rec %.4f" % (
            np.mean(2 * tp[k] / (ps[k] + ys[k])),
            np.mean(tp[k] / (ps[k] + eps)), np.mean(tp[k] / ys[k])))
        TP, PS, YS = tp.sum(), ps.sum(), ys.sum()
        print(" pixel-pooled:              dice %.4f  iou %.4f  prec %.4f  rec %.4f" % (
            2 * TP / (PS + YS), TP / (PS + YS - TP), TP / PS, TP / YS))


if __name__ == "__main__":
    main()
