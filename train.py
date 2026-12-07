"""
Step 2 - Train FaceNet with triplet loss and save the model file.

Triplet loss (FaceNet, Schroff et al. 2015):
    L = max( ||f(a)-f(p)||^2 - ||f(a)-f(n)||^2 + alpha , 0 )
    a = anchor, p = positive (same person), n = negative (different person), alpha = margin

Triplet mining: online SEMI-HARD mining (default, as in the FaceNet paper); "batch-hard" also available
    Each batch holds P people x K images. For every anchor in the batch we pick
      - the HARDEST positive  (same person, largest distance)
      - the HARDEST negative  (other person, smallest distance)
    computed on the fly from the batch distance matrix (no offline triplet list).

Output: models/facenet_mini.pt   (weights + config + verification threshold)
        models/training_log.csv  (loss / validation accuracy per epoch)

Usage: python train.py [--epochs 60]
"""
import argparse, csv, os, random, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from PIL import Image
from facenet_model import FaceNetMini, train_tf, eval_tf, EMB_DIM, IMG_H, IMG_W

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--P", type=int, default=8, help="people per batch")
ap.add_argument("--K", type=int, default=4, help="images per person per batch")
ap.add_argument("--margin", type=float, default=0.4, help="alpha in the triplet loss")
ap.add_argument("--mining", choices=["semihard", "batchhard"], default="semihard")
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--steps", type=int, default=40, help="batches per epoch")
ap.add_argument("--out", default="models/facenet_mini.pt")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
torch.set_num_threads(max(1, torch.get_num_threads()))
device = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------- data ----------------
def list_images(root):
    if not Path(root).is_dir():
        raise SystemExit(f"error: '{root}' not found. Run step 1 first:  python prepare_data.py <att_faces_folder>")
    items = []
    for label, person in enumerate(sorted(p for p in Path(root).iterdir() if p.is_dir())):
        for img in sorted(person.glob("*.png")):
            items.append((str(img), label, person.name))
    return items


class FaceSet(Dataset):
    def __init__(self, items, tf):
        self.items, self.tf = items, tf
        self.cache = {p: Image.open(p).convert("L").copy() for p, _, _ in items}
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, y, _ = self.items[i]
        return self.tf(self.cache[p]), y


class PKSampler(Sampler):
    """Yields batches of P identities x K images each (needed for batch-hard mining)."""
    def __init__(self, labels, P, K, steps):
        self.by_label = {}
        for i, y in enumerate(labels): self.by_label.setdefault(y, []).append(i)
        self.P, self.K, self.steps = P, K, steps
    def __iter__(self):
        for _ in range(self.steps):
            batch = []
            for y in random.sample(list(self.by_label), self.P):
                batch += random.sample(self.by_label[y], self.K)
            yield batch
    def __len__(self): return self.steps


# train = all images of the training people; val = NEW people (model selection + threshold)
tr_items = list_images(Path(args.data) / "train")
va_items = list_images(Path(args.data) / "val")
unseen_items = list_images(Path(args.data) / "unseen")

train_ds = FaceSet(tr_items, train_tf)
loader = DataLoader(train_ds, batch_sampler=PKSampler([y for _, y, _ in tr_items], args.P, args.K, args.steps))
print(f"train images {len(tr_items)}  val (new people) images {len(va_items)}  test (new people) images {len(unseen_items)}")


# ---------------- loss ----------------
def semi_hard_triplet_loss(emb, labels, margin):
    """
    FaceNet paper's online SEMI-HARD mining (Schroff et al. 2015, section 3.2).
    For every (anchor, positive) pair in the batch choose a negative n with
            d(a,p) < d(a,n) < d(a,p) + margin       (semi-hard: inside the margin band)
    taking the closest such n. If none exists, take the farthest negative (easy) - as in
    TensorFlow's tfa.losses.TripletSemiHardLoss.
    Semi-hard avoids the collapse (all embeddings -> one point) that pure hardest-negative
    mining causes early in training.
    """
    d = torch.cdist(emb, emb).pow(2)
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    a_idx, p_idx = torch.where(same & ~eye)                 # all anchor-positive pairs
    d_ap = d[a_idx, p_idx]                                  # (n_pairs,)
    d_an = d[a_idx]                                         # (n_pairs, B) distances anchor -> every image
    neg = ~same[a_idx]                                      # which of those are negatives
    semi = neg & (d_an > d_ap[:, None]) & (d_an < d_ap[:, None] + margin)
    semi_neg = d_an.masked_fill(~semi, float("inf")).min(1).values
    easy_neg = d_an.masked_fill(~neg, float("-inf")).max(1).values
    has_semi = torch.isfinite(semi_neg)
    chosen = torch.where(has_semi, semi_neg, easy_neg)
    loss = torch.relu(d_ap - chosen + margin)
    active = (loss > 0).float().mean().item()
    return loss.mean(), active, d_ap.mean().item(), chosen.mean().item()


def batch_hard_triplet_loss(emb, labels, margin):
    d = torch.cdist(emb, emb).pow(2)                       # squared distance matrix  (B x B)
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    hardest_pos = (d * (same & ~eye)).max(1).values        # farthest same-person image
    hardest_neg = d.masked_fill(same, float("inf")).min(1).values  # closest other-person image
    loss = torch.relu(hardest_pos - hardest_neg + margin)
    active = (loss > 0).float().mean().item()              # fraction of triplets still violating margin
    return loss.mean(), active, hardest_pos.mean().item(), hardest_neg.mean().item()


# ---------------- evaluation: pair verification ----------------
@torch.no_grad()
def embed_items(model, items):
    model.eval()
    x = torch.stack([eval_tf(Image.open(p)) for p, _, _ in items]).to(device)
    e = torch.cat([model(x[i:i + 64]) for i in range(0, len(x), 64)]).cpu()
    return e, torch.tensor([y for _, y, _ in items])


def verification(emb, labels):
    """All pairs: best accuracy over thresholds, and that threshold."""
    d = torch.cdist(emb, emb).pow(2)
    iu = torch.triu_indices(len(labels), len(labels), 1)
    dist = d[iu[0], iu[1]].numpy()
    same = (labels[iu[0]] == labels[iu[1]]).numpy()
    best_acc, best_t = 0, 1.0
    for t in np.arange(0.0, 4.0, 0.01):
        pred = dist < t
        # balanced accuracy, because different-person pairs vastly outnumber same-person pairs
        acc = 0.5 * ((pred & same).sum() / same.sum() + (~pred & ~same).sum() / (~same).sum())
        if acc > best_acc: best_acc, best_t = acc, float(t)
    return best_acc, best_t, dist[same].mean(), dist[~same].mean()


# ---------------- training loop ----------------
model = FaceNetMini(EMB_DIM).to(device)
opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
print(f"parameters: {sum(p.numel() for p in model.parameters()):,}   device: {device}")

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
log_path = Path(args.out).parent / "training_log.csv"
# write model + log to .tmp files and swap them in only when training finishes,
# so a crashed / interrupted run never leaves a new log next to an old model (or vice versa)
tmp_log, tmp_model = Path(f"{log_path}.tmp"), Path(f"{args.out}.tmp")
log = open(tmp_log, "w", newline=""); w = csv.writer(log)
w.writerow(["epoch", "loss", "active_triplets", "d_pos", "d_neg", "val_acc", "unseen_acc", "unseen_threshold"])

best = -1
t0 = time.time()
for epoch in range(1, args.epochs + 1):
    model.train()
    stats = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        loss_fn = semi_hard_triplet_loss if args.mining == "semihard" else batch_hard_triplet_loss
        loss, active, dp, dn = loss_fn(model(x), y, args.margin)
        opt.zero_grad(); loss.backward(); opt.step()
        stats.append((loss.item(), active, dp, dn))
    sched.step()
    L, A, DP, DN = np.mean(stats, axis=0)

    va_acc, va_t, _, _ = verification(*embed_items(model, va_items))
    un_acc, un_t, un_dp, un_dn = verification(*embed_items(model, unseen_items))
    w.writerow([epoch, f"{L:.4f}", f"{A:.3f}", f"{DP:.3f}", f"{DN:.3f}", f"{va_acc:.4f}", f"{un_acc:.4f}", f"{un_t:.2f}"]); log.flush()
    print(f"ep {epoch:3d} | loss {L:.3f} active {A:.2f} | d+ {DP:.2f} d- {DN:.2f} | "
          f"val acc {va_acc:.3f} @t={va_t:.2f} | test-people acc {un_acc:.3f} @t={un_t:.2f} | {time.time()-t0:.0f}s")

    # model selection + threshold use the VAL people only; the unseen/test people are never used for choices
    if va_acc >= best:
        best = va_acc
        torch.save({
            "state_dict": model.state_dict(),
            "emb_dim": EMB_DIM,
            "threshold": float(va_t),                   # distance below this => same person
            "epoch": epoch,
            "val_acc": float(va_acc),
            "margin": args.margin,
            "input_size": [IMG_H, IMG_W],
        }, tmp_model)

log.close()
os.replace(tmp_model, args.out)
os.replace(tmp_log, log_path)
print(f"\nsaved best model (val acc {best:.3f}) -> {args.out}\nlog -> {log_path}")
