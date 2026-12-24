"""Shared inference helpers for pipeline.py and anchor_test.py (must match Part D / Part A training code)."""
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms


# ------------------------------------------------------------------ few-shot embedder (Part D)
class Embedder(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        bb = models.resnet50(weights=None); bb.fc = nn.Identity(); self.bb = bb
        self.head = nn.Sequential(nn.Linear(2048, 512), nn.ReLU(), nn.Linear(512, dim))

    def forward(self, x):
        return F.normalize(self.head(self.bb(x)), dim=-1)


def load_embedder(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("model") or ck.get("state_dict") or ck
    dim = ck.get("emb_dim")
    if dim is None:
        for k, v in sd.items():
            if k.endswith("weight") and getattr(v, "ndim", 0) == 2 and v.shape[0] in (128, 256, 512):
                dim = int(v.shape[0])
        if dim is None:
            raise KeyError(f"no emb_dim in {path}; keys: {sorted(ck.keys())}")
    m = Embedder(dim); m.load_state_dict(sd); m.to(device).eval()
    size = ck.get("img", ck.get("img_size", 224))
    mean = ck.get("mean", [0.485, 0.456, 0.406]); std = ck.get("std", [0.229, 0.224, 0.225])
    tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                             transforms.Normalize(mean, std)])
    return m, tf


@torch.inference_mode()
def embed(model, tf, images, device):
    """images: list of PIL RGB images -> [N, d] normalized embeddings."""
    x = torch.stack([tf(im.convert("RGB")) for im in images]).to(device)
    return model(x).float().cpu()


def load_prototypes(path, device):
    d = torch.load(path, map_location="cpu", weights_only=False)
    names = d.get("names", d.get("class_names", d.get("species")))
    protos = d.get("prototypes", d.get("protos"))
    if names is None or protos is None:
        raise KeyError(f"no names/prototypes in {path}; keys: {sorted(d.keys())}")
    return list(names), protos.float().to(device)


# ------------------------------------------------------------------ Part A / E classifiers (torchvision)
def load_classifier(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    arch, n = ck["arch"], len(ck["class_names"])
    if arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=None); m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)
    elif arch == "resnet50":
        m = models.resnet50(weights=None); m.fc = nn.Linear(m.fc.in_features, n)
    elif arch == "convnext_tiny":
        m = models.convnext_tiny(weights=None); m.classifier[2] = nn.Linear(m.classifier[2].in_features, n)
    else:
        raise ValueError(arch)
    m.load_state_dict(ck["state_dict"]); m.to(device).eval()
    s = ck["img_size"]
    tf = transforms.Compose([transforms.Resize(int(s * 1.14)), transforms.CenterCrop(s), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    return m, ck["class_names"], tf


@torch.inference_mode()
def classify(model, tf, img, device, allowed=None):
    logits = model(tf(img.convert("RGB")).unsqueeze(0).to(device))[0].float()
    if allowed is not None:                      # restrict to a subset of classes (e.g. only the predicted parent's breeds)
        mask = torch.full_like(logits, float("-inf")); mask[allowed] = 0; logits = logits + mask
    p = logits.softmax(0); i = int(p.argmax())
    return i, float(p[i])


# ------------------------------------------------------------------ bird input preparation (same as Part D)
def yolo_top_box(yolo, img, conf=0.05):
    """Returns (best_box_xyxy or None, [(box, conf), ...]) for a PIL image."""
    r = yolo.predict(img, imgsz=640, conf=conf, verbose=False)[0]
    if len(r.boxes) == 0:
        return None, []
    boxes = [(b.tolist(), float(c)) for b, c in zip(r.boxes.xyxy, r.boxes.conf)]
    return max(boxes, key=lambda t: t[1])[0], boxes


def crop_with_pad(img, box, pad=0.10):
    if box is None:
        return img                                # no detection -> whole image
    W, H = img.size; x1, y1, x2, y2 = box; pw, ph = (x2 - x1) * pad, (y2 - y1) * pad
    return img.crop((max(0, x1 - pw), max(0, y1 - ph), min(W, x2 + pw), min(H, y2 + ph)))


def keep_class(img, mask, class_id, seg_utils):
    """Animal pixels kept, rest black. If the mask has no pixel of that class -> original image."""
    if (mask == class_id).sum() == 0:
        return img.convert("RGB")
    return Image.fromarray(seg_utils.apply_mask(img.convert("RGB"), mask, class_id))
