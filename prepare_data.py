"""
Step 1 - Prepare the dataset.

Input : a folder with one sub-folder per person (AT&T/ORL layout: s1/1.pgm ... s40/10.pgm)
Output: data/train/<person>/*.png   -> people the network LEARNS from (30)
        data/val/<person>/*.png     -> NEW people used to pick the best epoch + distance threshold (5)
        data/unseen/<person>/*.png  -> NEW people used ONLY for the final test (5)
   Splitting by PERSON (not by image) is what makes this a real FaceNet test:
   the model must recognise faces it never saw, without retraining.

Usage: python prepare_data.py <source_folder> [--val 5 --unseen 5]
"""
import argparse, random, shutil
from pathlib import Path
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("source")
ap.add_argument("--out", default="data")
ap.add_argument("--val", type=int, default=5, help="identities for threshold/model selection")
ap.add_argument("--unseen", type=int, default=5, help="identities held out for the final test")
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

src = Path(args.source)
if not src.is_dir():
    raise SystemExit(f"error: source folder '{src}' does not exist")
people = sorted({p.parent for p in src.rglob("*") if p.suffix.lower() in {".pgm", ".png", ".jpg", ".jpeg"}})
min_train = 8   # train.py samples P=8 people per batch by default
if len(people) < args.val + args.unseen + min_train:
    raise SystemExit(f"error: found {len(people)} person folders with images in '{src}', "
                     f"need at least {args.val + args.unseen + min_train} (val {args.val} + unseen {args.unseen} + train {min_train})")
random.Random(args.seed).shuffle(people)
unseen = people[: args.unseen]
val = people[args.unseen : args.unseen + args.val]
train = people[args.unseen + args.val :]

out = Path(args.out)
shutil.rmtree(out, ignore_errors=True)
for split, folders in [("train", train), ("val", val), ("unseen", unseen)]:
    for folder in folders:
        name = folder.name
        dst = out / split / name
        dst.mkdir(parents=True, exist_ok=True)
        for img in sorted(folder.iterdir()):
            if img.suffix.lower() in {".pgm", ".png", ".jpg", ".jpeg"}:
                Image.open(img).convert("L").save(dst / (img.stem + ".png"))

print(f"train identities : {len(train)}")
print(f"val identities   : {len(val)}  -> {[f.name for f in val]}")
print(f"unseen identities: {len(unseen)}  -> {[f.name for f in unseen]}")
print(f"saved to {out.resolve()}")
