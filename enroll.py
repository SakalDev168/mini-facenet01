"""
Step 4a - APPLY: register people into a face database (no retraining needed!).

This is the key FaceNet property: the network was trained once; to add a new person
you just compute embeddings of a few of their photos and store them.

Input : a folder with one sub-folder per person, e.g.
            gallery/
              Alice/ img1.png img2.png
              Bob/   img1.jpg
Output: face_db.npz   (names + one averaged, L2-normalised 128-d template per person)

Usage: python enroll.py <gallery_folder> [--db face_db.npz]
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from facenet_model import load_model, embed_image, model_fingerprint

ap = argparse.ArgumentParser()
ap.add_argument("gallery")
ap.add_argument("--model", default="models/facenet_mini.pt")
ap.add_argument("--db", default="face_db.npz")
args = ap.parse_args()

model, threshold = load_model(args.model)
names, templates = [], []
for person in sorted(p for p in Path(args.gallery).iterdir() if p.is_dir()):
    imgs = [p for p in person.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".pgm", ".bmp"}]
    if not imgs:
        continue
    embs = torch.stack([embed_image(model, p) for p in imgs])
    t = embs.mean(0); t = t / t.norm()                     # average then re-normalise onto the sphere
    names.append(person.name); templates.append(t.numpy())
    print(f"enrolled {person.name:<12} from {len(imgs)} image(s)")

if not names:
    raise SystemExit(f"error: no person sub-folders with images found in '{args.gallery}'")
np.savez(args.db, names=np.array(names), templates=np.stack(templates), threshold=threshold,
         model_fp=model_fingerprint(args.model))
print(f"\n{len(names)} people saved to {args.db}  (match threshold {threshold:.2f})")
