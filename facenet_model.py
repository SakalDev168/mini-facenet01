"""
The FaceNet-style network and shared helpers.

FaceNet idea in one line:
    image  --CNN-->  128-d vector f(x)  --L2 normalise-->  point on a unit hypersphere
    same person  -> points close together, different people -> far apart
    distance d(a,b) = ||f(a) - f(b)||^2   (range 0..4 because ||f|| = 1)

The original paper uses Inception/ZF nets on 200M images. This is a small CNN
(about 0.6M parameters) so it trains on a laptop CPU in a few minutes.
"""
import hashlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T

IMG_H, IMG_W = 112, 96          # input size (grayscale)
EMB_DIM = 128                   # embedding size, same as FaceNet


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class FaceNetMini(nn.Module):
    def __init__(self, emb_dim=EMB_DIM):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 32),    # 112x96 -> 56x48
            conv_block(32, 64),   # -> 28x24
            conv_block(64, 128),  # -> 14x12
            conv_block(128, 128), # -> 7x6
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(128, emb_dim)

    def forward(self, x):
        x = self.pool(self.features(x)).flatten(1)
        x = self.fc(self.dropout(x))
        return F.normalize(x, p=2, dim=1)          # ||f(x)||_2 = 1  (FaceNet constraint)


# ---- preprocessing (must be identical in training, evaluation and inference) ----
eval_tf = T.Compose([
    T.Grayscale(1),
    T.Resize((IMG_H, IMG_W)),
    T.ToTensor(),
    T.Normalize([0.5], [0.5]),
])

train_tf = T.Compose([
    T.Grayscale(1),
    T.Resize((IMG_H, IMG_W)),
    T.RandomHorizontalFlip(),
    T.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.9, 1.1), shear=5),
    T.ColorJitter(brightness=0.4, contrast=0.4),
    T.RandomApply([T.GaussianBlur(3)], p=0.2),
    T.ToTensor(),
    T.Normalize([0.5], [0.5]),
    T.RandomErasing(p=0.3, scale=(0.02, 0.12)),   # simulates occlusion (glasses, hand, ...)
])


def sq_dist(a, b):
    """Squared Euclidean distance between two (L2-normalised) embeddings. Equals 2 - 2 a.b"""
    return float(((a - b) ** 2).sum())


def model_fingerprint(path="models/facenet_mini.pt"):
    """Short hash of the model file. Stored in face_db.npz so recognize.py can tell
    when the database was built with a different (older) model."""
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def load_model(path="models/facenet_mini.pt", device="cpu"):
    ckpt = torch.load(path, map_location=device)
    model = FaceNetMini(ckpt.get("emb_dim", EMB_DIM)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt.get("threshold", 1.0)


@torch.no_grad()
def embed_image(model, img_path_or_pil, device="cpu"):
    img = img_path_or_pil if isinstance(img_path_or_pil, Image.Image) else Image.open(img_path_or_pil)
    x = eval_tf(img.convert("L")).unsqueeze(0).to(device)
    return model(x)[0].cpu()
