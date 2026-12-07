"""
Step 3 - Evaluate the trained model on people it has NEVER seen (data/unseen = test people).

Two FaceNet tasks:
  1. Verification   : "are these two images the same person?"  -> d < threshold
  2. Identification : enroll 1 or a few images per person (gallery), recognise the rest (probes)

Also writes:
  results/distance_histogram.png  -> same-person vs different-person distance distributions
  results/training_curve.png      -> loss and accuracy per epoch

Usage: python evaluate.py
"""
from pathlib import Path
import csv
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from facenet_model import load_model, embed_image

model, threshold = load_model("models/facenet_mini.pt")
root = Path("data/unseen")
if not root.is_dir():
    raise SystemExit(f"error: '{root}' not found. Run step 1 first:  python prepare_data.py <att_faces_folder>")
people = sorted(p.name for p in root.iterdir() if p.is_dir())
paths, labels = [], []
for i, name in enumerate(people):
    for img in sorted((root / name).glob("*.png"), key=lambda p: int(p.stem)):
        paths.append(img); labels.append(i)
labels = np.array(labels)
E = torch.stack([embed_image(model, p) for p in paths]).numpy()
D = ((E[:, None, :] - E[None, :, :]) ** 2).sum(-1)          # squared distances

# ---------- 1. verification ----------
iu = np.triu_indices(len(labels), 1)
dist, same = D[iu], labels[iu[0]] == labels[iu[1]]
pred = dist < threshold
tar = (pred & same).sum() / same.sum()          # true accept rate
far = (pred & ~same).sum() / (~same).sum()      # false accept rate
print(f"Test (unseen) people: {len(people)}, images: {len(paths)}")
print(f"Threshold (from training validation): {threshold:.2f}")
print(f"Verification  same-person pairs accepted (TAR): {tar*100:.1f}%  | different-person pairs wrongly accepted (FAR): {far*100:.1f}%")
print(f"Mean distance  same person: {dist[same].mean():.3f}   different people: {dist[~same].mean():.3f}")

# ---------- 2. identification ----------
for n_enroll in (1, 3, 5):
    gallery_idx = [i for i in range(len(paths)) if int(paths[i].stem) <= n_enroll]
    probe_idx = [i for i in range(len(paths)) if int(paths[i].stem) > n_enroll]
    # each person's gallery template = mean of their enrolled embeddings (re-normalised)
    templates = np.stack([E[[i for i in gallery_idx if labels[i] == c]].mean(0) for c in range(len(people))])
    templates /= np.linalg.norm(templates, axis=1, keepdims=True)
    d = ((E[probe_idx][:, None, :] - templates[None]) ** 2).sum(-1)
    acc = (d.argmin(1) == labels[probe_idx]).mean()
    print(f"Identification with {n_enroll} enrolled image(s)/person: rank-1 accuracy {acc*100:.1f}%  ({len(probe_idx)} probes)")

# ---------- plots ----------
out = Path("results"); out.mkdir(exist_ok=True)
plt.figure(figsize=(7, 4))
plt.hist(dist[~same], bins=60, alpha=.6, density=True, label="different people")
plt.hist(dist[same], bins=60, alpha=.6, density=True, label="same person")
plt.axvline(threshold, color="k", ls="--", label=f"threshold {threshold:.2f}")
plt.xlabel("squared L2 distance ||f(a) - f(b)||²"); plt.ylabel("density")
plt.title("Test (unseen) identities: distance distribution"); plt.legend(); plt.tight_layout()
plt.savefig(out / "distance_histogram.png", dpi=130)

log = list(csv.DictReader(open("models/training_log.csv")))
ep = [int(r["epoch"]) for r in log]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(ep, [float(r["loss"]) for r in log]); ax[0].set_title("triplet loss (semi-hard mining)"); ax[0].set_xlabel("epoch")
ax[1].plot(ep, [float(r["val_acc"]) for r in log], label="val people (new, used for selection)")
ax[1].plot(ep, [float(r["unseen_acc"]) for r in log], label="test people (new, never used)")
ax[1].set_title("pair verification accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
plt.tight_layout(); plt.savefig(out / "training_curve.png", dpi=130)
print("plots saved to results/")
