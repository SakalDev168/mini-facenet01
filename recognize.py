"""
Step 4b - APPLY: recognise who is in an image (identification) or compare two images (verification).

Identification:  python recognize.py identify <image> [<image> ...]
    -> nearest template in face_db.npz; if distance >= threshold -> "Unknown"

Verification:    python recognize.py verify <imageA> <imageB>
    -> distance and SAME / DIFFERENT

The input image must already be a cropped face (as in the AT&T dataset).
For full photos, run a face detector first (e.g. YOLOv8-face / MTCNN) and pass the crop.
"""
import argparse
import numpy as np
from facenet_model import load_model, embed_image, sq_dist, model_fingerprint

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["identify", "verify"])
ap.add_argument("images", nargs="+")
ap.add_argument("--model", default="models/facenet_mini.pt")
ap.add_argument("--db", default="face_db.npz")
args = ap.parse_args()

model, threshold = load_model(args.model)

if args.mode == "verify":
    if len(args.images) != 2:
        ap.error(f"verify needs exactly 2 images, got {len(args.images)}")
    a, b = (embed_image(model, p) for p in args.images[:2])
    d = sq_dist(a, b)
    print(f"distance = {d:.3f}  (threshold {threshold:.2f})  ->  {'SAME person' if d < threshold else 'DIFFERENT people'}")
else:
    db = np.load(args.db)
    names, T, thr = db["names"], db["templates"], float(db["threshold"])
    fp = model_fingerprint(args.model)
    if "model_fp" not in db.files:
        print(f"warning: {args.db} has no model fingerprint (old format); if the model was retrained, "
              f"re-run:  python enroll.py <gallery>")
    elif str(db["model_fp"]) != fp:
        raise SystemExit(f"error: {args.db} was built with a different model than {args.model}.\n"
                         f"Re-enroll first:  python enroll.py <gallery> --model {args.model} --db {args.db}")
    for p in args.images:
        e = embed_image(model, p).numpy()
        d = ((T - e) ** 2).sum(1)                       # distance to every enrolled person
        order = d.argsort()
        best = order[0]
        who = names[best] if d[best] < thr else "Unknown"
        top3 = ", ".join(f"{names[i]}={d[i]:.2f}" for i in order[:3])
        print(f"{p}: {who:<10} (distance {d[best]:.3f}, threshold {thr:.2f}) | top-3: {top3}")
