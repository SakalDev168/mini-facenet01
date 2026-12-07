# FaceNet-Mini: train a FaceNet model from scratch, then use it

A small, complete FaceNet project: **data → triplet-loss training → model file → evaluation → enroll → recognize**.
It runs on a CPU (no GPU needed). Training takes about 18 minutes on 2 CPU cores.

```
image ──CNN──► 128-d vector ──L2-normalise──► point on unit sphere
same person      → small distance ‖f(a)−f(b)‖²
different people → large distance          (range 0 … 4)
```

## Project files

| File | Step | What it does |
|---|---|---|
| `prepare_data.py` | 1 | Splits the dataset **by person**: 30 train / 5 val / 5 test (unseen) |
| `facenet_model.py` | – | The CNN (≈0.6 M params, 128-d L2-normalised output), preprocessing, helpers |
| `train.py` | 2 | Triplet loss + online **semi-hard** mining (as in the FaceNet paper). Saves `models/facenet_mini.pt` |
| `evaluate.py` | 3 | Verification (TAR/FAR) and identification accuracy on **people never seen in training**, plus plots |
| `enroll.py` | 4a | **Apply**: registers people from a folder of photos into `face_db.npz`. No retraining. |
| `recognize.py` | 4b | **Apply**: `identify` (who is this? or Unknown) and `verify` (same person?) |
| `models/facenet_mini.pt` | output | Trained weights + threshold + config |
| `models/training_log.csv` | output | Loss and accuracy per epoch |
| `results/` | output | `training_curve.png`, `distance_histogram.png`, `evaluation.txt` |
| `demo/` | example | Gallery (3 photos × 4 unseen people) and probe images |

## Run it

```bash
pip install torch torchvision pillow numpy matplotlib

python prepare_data.py path/to/att_faces          # folder with s1/ … s40/
python train.py --epochs 50                       # -> models/facenet_mini.pt
python evaluate.py                                # -> results/

python enroll.py demo/gallery                     # -> face_db.npz
python recognize.py identify demo/probes/*.png
python recognize.py verify imgA.png imgB.png
```

To use your own people, make `my_gallery/<name>/*.jpg` containing **cropped faces**, then run `enroll.py my_gallery`.

## Dataset

AT&T "Database of Faces" (formerly ORL): 40 people × 10 grayscale images (92×112), already cropped.
Credit: AT&T Laboratories Cambridge. The split is by person, so the 5 test people are never used for training or for any decision.

## How training works (train.py)

**Triplet loss:** `L = max(‖f(a)−f(p)‖² − ‖f(a)−f(n)‖² + α, 0)`, with α = 0.4

**Batch sampling (P×K):** each batch has 8 people × 4 images, so every image has positives and negatives inside the batch.

**Semi-hard mining:** for every anchor–positive pair, pick a negative with `d(a,p) < d(a,n) < d(a,p) + α`.

> **Lesson learned:** the first attempt used *batch-hard* mining (always the hardest negative).
> All embeddings collapsed to one point: loss stuck at α, distances near 0, accuracy 50%.
> This is the failure the FaceNet paper warns about, and the reason it uses semi-hard negatives.
> You can reproduce it with `python train.py --mining batchhard`.

**Threshold:** the distance threshold and the best epoch are chosen on the 5 **val** people, who are not in the training set.
An earlier version picked the threshold on images of the training people. That threshold (0.50) was too strict for new faces.

## Results (5 test people the model never saw)

| Metric | Value |
|---|---|
| Mean squared distance, same person | 0.49 |
| Mean squared distance, different people | 1.28 |
| Verification at threshold 0.57: same-person pairs accepted (TAR) | 64.9 % |
| Verification at threshold 0.57: different pairs wrongly accepted (FAR) | 19.5 % |
| Identification, 1 enrolled photo per person | 57.8 % |
| Identification, 3 enrolled photos per person | **71.4 %** |
| Identification, 5 enrolled photos per person | 68.0 % |

On val people (not trained on, but used to choose the epoch and threshold), the best pair accuracy is 91.5 %.

### Why it is not 99 %, and what that means for a thesis

FaceNet's 99.6 % on LFW came from training on about 200 M images of 8 M people. This model saw **30 people**.
A face-embedding network generalises with the **number of identities**, not the number of epochs.
The gap between the val and test curves in `results/training_curve.png` shows this.

For a real system (for example an attendance system with YOLOv8 detection), the usual approach is:
1. Detect and align the face (YOLOv8-face / MTCNN). Crop to 160×160.
2. Use a **pretrained** FaceNet (InceptionResnetV1 trained on VGGFace2, e.g. from `facenet-pytorch`).
   Optionally fine-tune it with this same `train.py` loss on your own people.
3. Enroll 3–5 photos per person (`enroll.py` logic). Recognise with nearest template + threshold (`recognize.py` logic).

The training, mining, threshold, enroll and recognize code here works unchanged for step 2. You swap `FaceNetMini` for the pretrained network and use RGB 160×160 input.

### Ideas to try
- Train with more identities, e.g. a subset of CASIA-WebFace or VGGFace2. This matters most.
- Change `--margin` (0.2 is what FaceNet used) and the embedding size.
- Compare semi-hard and batch-hard after a semi-hard warm-up.
- Plot a ROC curve and report TAR at FAR = 1 % (the standard face-verification metric).
