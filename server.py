"""Feathersight - one recorded pipeline run, replayed stage by stage.

POST /run            upload one image, run the pipeline once, cache every stage frame, return JSON
GET  /               the page
GET  /runs/<id>/<f>  a cached stage artifact
GET  /healthz        readiness plus which model files are present
"""
import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
MODELS = Path(os.environ.get("MODELS_DIR", HERE / "models"))
RUNS = Path(os.environ.get("RUNS_DIR", HERE / "runs"))
STATIC = HERE / "static"
RUNS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))

PALETTE = np.array([[0, 0, 0], [230, 50, 50], [50, 200, 70], [60, 90, 230]], dtype=np.uint8)
PARENT_ID = {"bird": 1, "cat": 2, "dog": 3}
DEFAULT_THRESHOLD = 0.55

MODEL_FILES = {
    "parent": ("best_parent_efficientnet_b0.pth", "Part A parent classifier"),
    "seg": ("best_multiclass_unet.pth", "Part B segmentation model"),
    "yolo": ("best_bird_yolo.pt", "Part C YOLO detector"),
    "crop_ckpt": ("best_fewshot_crop_pred.pth", "Part D1 few-shot embedder"),
    "crop_protos": ("prototypes_crop_pred.pt", "Part D1 prototypes"),
    "segfs_ckpt": ("best_fewshot_seg.pth", "Part D2 few-shot embedder"),
    "segfs_protos": ("prototypes_seg.pt", "Part D2 prototypes"),
    "catdog": ("best_catdog_seg.pth", "Part E cat/dog classifier"),
}
THRESHOLD_FILES = {"a": "threshold_crop_pred.json", "b": "threshold_seg.json"}
HEAD_FILE = "species_head_crop.pt"          # optional: linear head on frozen features
FINETUNED_FILE = "species_finetuned.pt"    # optional: fully fine-tuned backbone + classifier
# branch A scorer, in order of preference: species_finetuned.pt, species_head_crop.pt, prototypes

app = FastAPI(title="Feathersight")


def _importable(name):
    """True when the module can be imported from server.py's directory or sys.path."""
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def missing_files():
    gone = [f"{name}.py" for name in ("fewshot_utils", "seg_utils") if not _importable(name)]
    gone += [f"{label} ({fn})" for fn, label in MODEL_FILES.values() if not (MODELS / fn).exists()]
    return gone


def _read_threshold(name):
    """threshold_*.json may hold a float or a dict with a threshold-like key."""
    p = MODELS / name
    if not p.exists():
        return None
    try:
        raw = json.loads(p.read_text())
    except Exception as e:
        print(f"[threshold] {name} is not valid JSON ({e}); falling back to {DEFAULT_THRESHOLD}")
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    if isinstance(raw, dict):
        for key in ("threshold", "thr", "value", "best_threshold"):
            if isinstance(raw.get(key), (int, float)):
                return float(raw[key])
    print(f"[threshold] {name} has no usable number; falling back to {DEFAULT_THRESHOLD}")
    return None


def build_finetuned_net(nn, backbone, in_dim, n_cls):
    """The D1 backbone with a linear classifier on top, matching species_finetuned.pt's state_dict.

    Defined here rather than at module level because torch is imported lazily in Pipeline.load().
    """

    class _Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.classifier = nn.Linear(in_dim, n_cls)

        def forward(self, x):
            return self.classifier(self.backbone(x))

    return _Net()


def _remap_state_dict(src, net):
    """Map a checkpoint's keys onto net's keys without assuming one prefix layout.

    Accepts 'backbone.x' + 'classifier.x' (what the fine-tune notebook saves), a bare ResNet
    state dict with 'fc.' as the head, and a leading 'module.' or 'model.' wrapper.
    Returns (mapped, dropped).
    """
    target = set(net.state_dict().keys())
    mapped, dropped = {}, []
    for key, val in src.items():
        k = key
        for pre in ("module.", "model."):
            if k.startswith(pre):
                k = k[len(pre):]
        if k in target:
            mapped[k] = val
            continue
        cands = []
        if k.startswith("fc."):
            cands.append("classifier." + k[3:])
            cands.append("backbone." + k)
        if not k.startswith("backbone.") and not k.startswith("classifier."):
            cands.append("backbone." + k)
        hit = next((c for c in cands if c in target), None)
        if hit:
            mapped[hit] = val
        else:
            dropped.append(key)
    return mapped, dropped


class Pipeline:
    def __init__(self):
        self.lock = threading.Lock()
        self.ready = False

    def load(self):
        with self.lock:
            if self.ready:
                return
            gone = missing_files()
            if gone:
                msg = ("Missing files: " + "; ".join(gone) +
                       f". Put the checkpoints in {MODELS} and fewshot_utils.py / seg_utils.py next to server.py.")
                print("[startup] " + msg)
                raise FileNotFoundError(msg)

            import torch
            import fewshot_utils as fu
            import seg_utils
            from ultralytics import YOLO

            self.fu, self.seg_utils, self.torch = fu, seg_utils, torch
            self.dev = torch.device("cpu")

            def load_one(key, fn, *args):
                path = MODELS / MODEL_FILES[key][0]
                try:
                    return fn(*args)
                except Exception as e:
                    raise RuntimeError(f"Could not load {MODEL_FILES[key][1]} from {path}: "
                                       f"{type(e).__name__}: {e}") from e

            self.parent_m, self.parent_names, self.parent_tf = load_one(
                "parent", fu.load_classifier, str(MODELS / MODEL_FILES["parent"][0]), self.dev)
            self.seg_m, self.seg_meta, self.seg_dev = load_one(
                "seg", seg_utils.load_model, str(MODELS / MODEL_FILES["seg"][0]))
            self.yolo = load_one("yolo", YOLO, str(MODELS / MODEL_FILES["yolo"][0]))
            self.crop_m, self.crop_tf = load_one(
                "crop_ckpt", fu.load_embedder, str(MODELS / MODEL_FILES["crop_ckpt"][0]), self.dev)
            self.crop_names, self.crop_protos = load_one(
                "crop_protos", fu.load_prototypes, str(MODELS / MODEL_FILES["crop_protos"][0]), self.dev)
            self.sfs_m, self.sfs_tf = load_one(
                "segfs_ckpt", fu.load_embedder, str(MODELS / MODEL_FILES["segfs_ckpt"][0]), self.dev)
            self.sfs_names, self.sfs_protos = load_one(
                "segfs_protos", fu.load_prototypes, str(MODELS / MODEL_FILES["segfs_protos"][0]), self.dev)
            self.cd_m, self.cd_names, self.cd_tf = load_one(
                "catdog", fu.load_classifier, str(MODELS / MODEL_FILES["catdog"][0]), self.dev)

            self.crop_protos = self.crop_protos.float().cpu()

            # ---- branch A scorer: fine-tuned > frozen head > prototypes ----
            import torch.nn as nn

            self.scorer = "prototypes"
            self.ft_m = self.ft_names = None
            self.head_ready = False
            self.head_m = self.head_names = None

            ft_path = MODELS / FINETUNED_FILE
            head_path = MODELS / HEAD_FILE

            if ft_path.exists():
                try:
                    ck = torch.load(str(ft_path), map_location="cpu", weights_only=False)
                    ft_names = list(ck["names"])
                    in_dim = int(ck.get("in_dim", 256))
                    net = build_finetuned_net(nn, self.crop_m.bb, in_dim, len(ft_names))
                    src = ck.get("state_dict", ck)
                    mapped, dropped = _remap_state_dict(src, net)
                    missing, unexpected = net.load_state_dict(mapped, strict=False)
                    if dropped:
                        print(f"[startup] finetuned: {len(dropped)} checkpoint key(s) matched nothing, "
                              f"e.g. {dropped[:5]}")
                    if unexpected:
                        print(f"[startup] finetuned: {len(unexpected)} unexpected key(s), "
                              f"e.g. {list(unexpected)[:5]}")
                    if missing:
                        print(f"[startup] finetuned: {len(missing)} model key(s) missing from the checkpoint, "
                              f"e.g. {list(missing)[:5]}")
                        raise RuntimeError(f"{len(missing)} model keys missing from the checkpoint")
                    net.eval()
                    self.ft_m, self.ft_names = net, ft_names
                    self.scorer = "finetuned"
                    print(f"[startup] branch A scorer: finetuned ({ft_path.name}, "
                          f"{in_dim} -> {len(ft_names)} classes)")
                except Exception as e:
                    print(f"[startup] species_finetuned.pt present but unusable ({type(e).__name__}: {e}); "
                          f"trying the frozen head next")

            if self.scorer == "prototypes" and head_path.exists():
                try:
                    ck = torch.load(str(head_path), map_location="cpu", weights_only=False)
                    head_names = list(ck["names"])
                    in_dim = int(ck.get("in_dim", 256))
                    lin = nn.Linear(in_dim, len(head_names))
                    lin.load_state_dict(ck["state_dict"])
                    lin.eval()
                    self.head_m, self.head_names = lin, head_names
                    self.head_ready = True
                    self.scorer = "head"
                    print(f"[startup] branch A scorer: frozen head ({head_path.name}, "
                          f"{in_dim} -> {len(head_names)} classes)")
                except Exception as e:
                    print(f"[startup] species_head_crop.pt present but unusable ({type(e).__name__}: {e}); "
                          f"falling back to prototypes")

            if self.scorer == "prototypes":
                print(f"[startup] branch A scorer: prototypes ({len(self.crop_names)} classes)")

            raw = {k: _read_threshold(v) for k, v in THRESHOLD_FILES.items()}
            self.thr_source = {k: (THRESHOLD_FILES[k] if v is not None else "default") for k, v in raw.items()}
            self.thr = {k: (v if v is not None else DEFAULT_THRESHOLD) for k, v in raw.items()}

            self.ready = True
            print(f"[startup] models loaded on {self.dev}; thresholds a={self.thr['a']:.2f} "
                  f"({self.thr_source['a']}), b={self.thr['b']:.2f} ({self.thr_source['b']})")


PIPE = Pipeline()


def _font(size):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _label(img, text, sub=None, origin=(18, 18)):
    vis = img.convert("RGB").copy()
    d = ImageDraw.Draw(vis)
    x, y = origin
    f1 = _font(max(14, vis.width // 40))
    d.text((x, y), text, fill=(230, 235, 245), font=f1)
    if sub:
        d.text((x, y + f1.size + 8), sub, fill=(125, 133, 151), font=_font(max(11, vis.width // 60)))
    return vis


def _knn_frame(img, names, scores):
    """The input image with the top three prototypes stamped in a band underneath."""
    base = img.convert("RGBA").copy()
    w, h = base.size
    band = max(58, h // 5)
    overlay = Image.new("RGBA", (w, band), (8, 9, 12, 235))
    d = ImageDraw.Draw(overlay)
    f = _font(max(12, w // 30))
    fs = _font(max(10, w // 44))
    y = 8
    for i, (n, s) in enumerate(zip(names, scores)):
        d.text((12, y), f"{i + 1}. {n}", fill=(230, 235, 245) if i == 0 else (125, 133, 151), font=f)
        d.text((w - 74, y), f"{s:.3f}", fill=(46, 230, 214) if i == 0 else (125, 133, 151), font=fs)
        y += f.size + 4
    out = Image.new("RGBA", (w, h + band), (8, 9, 12, 255))
    out.paste(base, (0, 0))
    out.alpha_composite(overlay, (0, h))
    return out.convert("RGB")


def _threshold_frame(name, cosine, threshold, passed):
    w, h = 900, 400
    img = Image.new("RGB", (w, h), (8, 9, 12))
    d = ImageDraw.Draw(img)
    d.text((48, 44), "prototype match", fill=(125, 133, 151), font=_font(20))
    d.text((48, 78), name, fill=(230, 235, 245), font=_font(40))
    d.text((48, 142), f"cosine {cosine:.3f}   threshold {threshold:.2f}", fill=(125, 133, 151), font=_font(20))
    bx, by, bw, bh = 48, 196, w - 96, 12
    d.rounded_rectangle([bx, by, bx + bw, by + bh], radius=6, fill=(30, 35, 48))
    fill_w = int(bw * max(0.0, min(1.0, cosine)))
    d.rounded_rectangle([bx, by, bx + fill_w, by + bh], radius=6,
                        fill=(46, 230, 214) if passed else (251, 191, 36))
    tx = bx + int(bw * max(0.0, min(1.0, threshold)))
    d.line([tx, by - 12, tx, by + bh + 12], fill=(139, 92, 246), width=3)
    d.text((tx - 8, by + bh + 20), "thr", fill=(139, 92, 246), font=_font(16))
    d.text((48, 286), "pass" if passed else "below threshold, flag for review",
           fill=(52, 211, 153) if passed else (251, 191, 36), font=_font(24))
    return img


def _save(img, run_dir, filename):
    p = run_dir / filename
    img.convert("RGB").save(p, format="PNG")
    return p


def _next_run_number():
    counter = RUNS / "counter.json"
    n = 0
    if counter.exists():
        try:
            n = int(json.loads(counter.read_text()).get("n", 0))
        except Exception:
            n = 0
    n += 1
    counter.write_text(json.dumps({"n": n}))
    return n


def _bird_stages(fu, img, animal, mask_url, box, run_dir, url):
    """Stages 05-07 for a bird: crop embedding, branch A scoring, branch B scoring, threshold."""
    dev = PIPE.dev
    stages = []
    t = time.perf_counter()
    crop = fu.crop_with_pad(img, box)
    crop_png = _save(crop, run_dir, "05-embed-crop.png")
    emb_a = fu.embed(PIPE.crop_m, PIPE.crop_tf, [crop], dev)
    emb_b = fu.embed(PIPE.sfs_m, PIPE.sfs_tf, [animal], dev)
    ms_embed = int((time.perf_counter() - t) * 1000)

    t = time.perf_counter()
    sims_b = (emb_b.float().cpu() @ PIPE.sfs_protos.T)[0].numpy()
    order_b = sims_b.argsort()[::-1]
    name_b, cos_b = PIPE.sfs_names[int(order_b[0])], float(sims_b[order_b[0]])
    ru_b, ru_cos_b = PIPE.sfs_names[int(order_b[1])], float(sims_b[order_b[1]])

    if PIPE.scorer == "finetuned":
        scorer_a = "finetuned"
        xb = PIPE.crop_tf(crop.convert("RGB")).unsqueeze(0).to(dev)
        with PIPE.torch.no_grad():
            probs = PIPE.ft_m(xb).softmax(1)[0].cpu().numpy()
        order_a = probs.argsort()[::-1]
        name_a, cos_a = PIPE.ft_names[int(order_a[0])], float(probs[order_a[0]])
        ru_a, ru_cos_a = PIPE.ft_names[int(order_a[1])], float(probs[order_a[1]])
        score_word = "confidence"
        stage_name = "Fine-tuned classifier"
        stage_detail = f"{len(PIPE.ft_names)} classes · fine-tuned · {name_a} {cos_a:.3f}"
        stage_sub = f"backbone + linear classifier · softmax {cos_a:.3f}"
        top3_names = [PIPE.ft_names[int(i)] for i in order_a[:3]]
        top3_scores = [float(probs[i]) for i in order_a[:3]]
    elif getattr(PIPE, "head_ready", False):
        scorer_a = "head"
        with PIPE.torch.no_grad():
            probs = PIPE.head_m(emb_a.float().cpu())[0].softmax(0).numpy()
        order_a = probs.argsort()[::-1]
        name_a, cos_a = PIPE.head_names[int(order_a[0])], float(probs[order_a[0]])
        ru_a, ru_cos_a = PIPE.head_names[int(order_a[1])], float(probs[order_a[1]])
        score_word = "confidence"
        stage_name = "Species head"
        stage_detail = f"{len(PIPE.head_names)} classes · species head · {name_a} {cos_a:.3f}"
        stage_sub = f"linear head on 256-d features · softmax {cos_a:.3f}"
        top3_names = [PIPE.head_names[int(i)] for i in order_a[:3]]
        top3_scores = [float(probs[i]) for i in order_a[:3]]
    else:
        scorer_a = "prototypes"
        sims_a = (emb_a.float().cpu() @ PIPE.crop_protos.T)[0].numpy()
        order_a = sims_a.argsort()[::-1]
        name_a, cos_a = PIPE.crop_names[int(order_a[0])], float(sims_a[order_a[0]])
        ru_a, ru_cos_a = PIPE.crop_names[int(order_a[1])], float(sims_a[order_a[1]])
        score_word = "cosine"
        stage_name = "Prototypical kNN"
        stage_detail = f"{len(PIPE.crop_names)} prototypes · {name_a} {cos_a:.3f}"
        stage_sub = f"nearest of {len(PIPE.crop_names)} prototypes · cosine {cos_a:.3f}"
        top3_names = [PIPE.crop_names[int(i)] for i in order_a[:3]]
        top3_scores = [float(sims_a[i]) for i in order_a[:3]]

    knn_png = _save(_knn_frame(crop, top3_names, top3_scores), run_dir, "06-knn.png")
    ms_knn = int((time.perf_counter() - t) * 1000)

    stages.append(dict(key="embed", name="Embed", detail="ResNet-50 + head · 256-d, L2 normalised",
                       ms=ms_embed, image=url(crop_png), caption="256-d embedding",
                       sub="detector crop in, unit-length vector out · same head for both branches",
                       metrics=["ResNet-50 · branch A input", f"{ms_embed} ms"]))
    stages.append(dict(key="knn", name=stage_name, detail=stage_detail, ms=ms_knn,
                       image=url(knn_png), caption=name_a, sub=stage_sub,
                       metrics=[f"runner-up {ru_a}", f"{ru_cos_a:.3f}"]))

    t = time.perf_counter()
    pass_a, pass_b = cos_a >= PIPE.thr["a"], cos_b >= PIPE.thr["b"]
    thr_png = _save(_threshold_frame(name_a, cos_a, PIPE.thr["a"], pass_a), run_dir, "07-threshold.png")
    ms_thr = int((time.perf_counter() - t) * 1000)
    thr_src = PIPE.thr_source["a"] + ("" if scorer_a == "prototypes" else " + " + scorer_a)
    stages.append(dict(key="threshold", name="Threshold",
                       detail=f"{PIPE.thr['a']:.2f} · {'pass' if pass_a else 'flag'}",
                       ms=ms_thr, image=url(thr_png),
                       caption="above threshold" if pass_a else "below threshold",
                       sub=f"{score_word} {cos_a:.3f} vs threshold {PIPE.thr['a']:.2f} · source {thr_src}",
                       metrics=["threshold from " + thr_src, f"{ms_thr} ms"]))

    agree = name_a == name_b
    delta = abs(cos_a - cos_b)
    if not agree:
        vnote = "The two branches named different species. Flag for review."
    elif not (pass_a and pass_b):
        vnote = "Same species, but one branch scored below its threshold."
    else:
        vnote = "Both branches agree above threshold."

    branch_a = dict(title="Branch A · crop only", name=name_a, cosine=round(cos_a, 4),
                    score_kind=("cosine" if scorer_a == "prototypes" else "softmax"), scorer=scorer_a,
                    threshold=PIPE.thr["a"], passed=pass_a, runner_up=ru_a,
                    runner_up_cosine=round(ru_cos_a, 4), image=url(crop_png),
                    note=f"{scorer_a} · runner-up {ru_a} at {ru_cos_a:.3f}")
    branch_b = dict(title="Branch B · segmented", name=name_b, cosine=round(cos_b, 4),
                    threshold=PIPE.thr["b"], passed=pass_b, runner_up=ru_b,
                    runner_up_cosine=round(ru_cos_b, 4), image=mask_url,
                    note=f"runner-up {ru_b} at {ru_cos_b:.3f}")
    verdict = dict(label="agree" if agree else "disagree", delta=round(delta, 4), note=vnote)
    return stages, branch_a, branch_b, verdict


def run_pipeline(image, run_id):
    PIPE.load()
    fu, seg_utils = PIPE.fu, PIPE.seg_utils
    run_dir = RUNS / f"run-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    def url(p):
        return f"/runs/run-{run_id}/{p.name}"

    img = image.convert("RGB")
    stages = []
    t_all = time.perf_counter()

    # 01 input
    t = time.perf_counter()
    input_png = _save(img, run_dir, "01-input.png")
    ms = int((time.perf_counter() - t) * 1000)
    stages.append(dict(key="input", name="Input", detail=f"{img.width}×{img.height} · RGB", ms=ms,
                       image=url(input_png), caption="input",
                       sub="original upload · decoded once, EXIF stripped",
                       metrics=["Pillow decode", "sRGB · 8-bit"]))

    # 02 parent class
    t = time.perf_counter()
    pi, pconf = fu.classify(PIPE.parent_m, PIPE.parent_tf, img, PIPE.dev)
    parent = PIPE.parent_names[pi]
    parent_png = _save(_label(img, f"{parent}  {pconf:.3f}", "Part A parent classifier"), run_dir, "02-parent.png")
    ms = int((time.perf_counter() - t) * 1000)
    stages.append(dict(key="parent", name="Parent class", detail=f"EfficientNet-B0 · {parent} {pconf:.3f}",
                       ms=ms, image=url(parent_png), caption=parent,
                       sub=f"parent classifier · confidence {pconf:.3f}",
                       metrics=["EfficientNet-B0 · 224 px", f"{ms} ms"]))

    # 03 detect (bird only)
    box, boxes, best_conf = None, [], 0.0
    if parent == "bird":
        t = time.perf_counter()
        box, boxes = fu.yolo_top_box(PIPE.yolo, img)
        best_conf = max([c for _, c in boxes], default=0.0)
        vis = img.copy()
        d = ImageDraw.Draw(vis)
        width = max(2, img.width // 150)
        shown = [(b, c) for b, c in boxes if c >= 0.25] or ([(box, best_conf)] if box is not None else [])
        for b, c in shown:
            d.rectangle(list(b), outline=(46, 230, 214), width=width)
            d.text((b[0] + 4, b[1] + 4), f"bird {c:.2f}", fill=(46, 230, 214), font=_font(16))
        det_png = _save(vis, run_dir, "03-detect.png")
        ms = int((time.perf_counter() - t) * 1000)
        stages.append(dict(key="detect", name="Detect",
                           detail=f"YOLOv8s · {len(boxes)} box(es) · best {best_conf:.2f}",
                           ms=ms, image=url(det_png), caption=f"{len(boxes)} box(es)",
                           sub=f"best confidence {best_conf:.2f} · 10% padding around the top box",
                           metrics=["YOLOv8s · imgsz 640", f"{ms} ms"]))

    # 04 mask
    t = time.perf_counter()
    mask = seg_utils.predict_mask(PIPE.seg_m, img, PIPE.seg_meta, PIPE.seg_dev)
    cid = PARENT_ID[parent]
    kept = float((mask == cid).sum()) / float(mask.size) * 100.0
    animal = fu.keep_class(img, mask, cid, seg_utils)
    mask_png = _save(animal, run_dir, "04-mask.png")
    ms = int((time.perf_counter() - t) * 1000)
    stages.append(dict(key="mask", name="Mask", detail=f"U-Net · {kept:.1f}% pixels kept", ms=ms,
                       image=url(mask_png), caption=f"{parent} on #000",
                       sub=f"alpha matte applied to the crop · {kept:.1f}% of pixels kept",
                       metrics=["U-Net · resnet34 · 512 px", "mIoU 0.899 · animal mask 0.878"]))

    payload = dict(run_id=run_id, kind=parent,
                   parent=dict(label=parent, confidence=round(float(pconf), 4)),
                   detect=dict(count=len(boxes), best_confidence=round(float(best_conf), 4)),
                   mask=dict(pixels_kept=round(kept, 2)),
                   threshold_source=dict(a=PIPE.thr_source["a"], b=PIPE.thr_source["b"]))

    if parent == "bird":
        extra, branch_a, branch_b, verdict = _bird_stages(
            fu, img, animal, url(mask_png), box, run_dir, url)
        stages.extend(extra)
        payload.update(branch_a=branch_a, branch_b=branch_b, verdict=verdict)
    else:
        t = time.perf_counter()
        allowed = [i for i, n in enumerate(PIPE.cd_names) if n.startswith(parent + "/")]
        filtered = bool(allowed)
        ci, cconf = fu.classify(PIPE.cd_m, PIPE.cd_tf, animal, PIPE.dev, allowed=allowed or None)
        breed = PIPE.cd_names[ci].split("/", 1)[-1]
        breed_png = _save(_label(animal, breed, f"Part E · {cconf:.3f}"), run_dir, "05-breed.png")
        ms = int((time.perf_counter() - t) * 1000)
        stages.append(dict(key="embed", name="Embed", detail=f"EfficientNet-B0 · {len(PIPE.cd_names)} breeds",
                           ms=ms, image=url(breed_png), caption=breed,
                           sub=f"segmented {parent} in · breed confidence {cconf:.3f}",
                           metrics=["EfficientNet-B0 · 224 px", f"{ms} ms"]))
        stages.append(dict(key="knn", name="Prototypical kNN", detail="not used for cat and dog", ms=0,
                           image=url(breed_png), caption=breed,
                           sub="few-shot prototypes cover birds only", metrics=["skipped", "0 ms"]))
        stages.append(dict(key="threshold", name="Threshold", detail="softmax · argmax only", ms=0,
                           image=url(breed_png), caption=breed,
                           sub=f"single classifier path · confidence {cconf:.3f}",
                           metrics=["no cosine threshold", "0 ms"]))
        payload.update(
            branch_a=dict(title=f"Branch A · {parent} breed", name=breed, cosine=round(float(cconf), 4),
                          threshold=None, passed=True, runner_up="", runner_up_cosine=None,
                          image=url(breed_png),
                          note=(f"restricted to {parent}/ classes") if filtered
                          else "no matching class prefix, searched all breeds"),
            branch_b=dict(title="Branch B · segmented", name="not applicable", cosine=0.0, threshold=None,
                          passed=False, runner_up="", runner_up_cosine=None, image=url(mask_png),
                          note="few-shot branches cover birds only"),
            verdict=dict(label="n/a", delta=0.0,
                         note="cat and dog go through one classifier, so there is no cross-branch check."))

    payload["total_ms"] = int((time.perf_counter() - t_all) * 1000)
    payload["stages"] = stages
    (run_dir / "result.json").write_text(json.dumps(payload, indent=1))
    return payload


@app.post("/run")
async def run(file: UploadFile = File(...)):
    try:
        raw = await file.read()
        image = Image.open(__import__("io").BytesIO(raw))
    except Exception as e:
        return JSONResponse({"error": f"Could not read that file as an image: {e}"}, status_code=400)
    try:
        n = _next_run_number()
        payload = run_pipeline(image, f"{n:04d}")
    except FileNotFoundError as e:
        return JSONResponse({"error": str(e)}, status_code=503)
    except Exception as e:
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)
    payload["run_label"] = f"run #{payload.get('run_id', '0000')}"
    return JSONResponse(payload)


@app.get("/healthz")
async def healthz():
    return {"ready": PIPE.ready, "missing": missing_files(), "models_dir": str(MODELS),
            "species_head": bool(getattr(PIPE, "head_ready", False)),
            "branch_a_scorer": (getattr(PIPE, "scorer", "prototypes") if PIPE.ready else "not loaded yet")}


@app.get("/runs/{run_id}/{filename}")
async def artifact(run_id: str, filename: str):
    base = (RUNS / run_id).resolve()
    if RUNS.resolve() not in base.parents and base != RUNS.resolve():
        return JSONResponse({"error": "bad run id"}, status_code=400)
    p = (base / filename).resolve()
    if base not in p.parents or not p.is_file():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(p)


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))


@app.get("/api/runs")
async def api_runs(limit: int = 40):
    """Read-only gallery feed: the newest recorded runs, each with its cached stage frames."""
    runs = []
    if RUNS.exists():
        for d in sorted((p for p in RUNS.iterdir() if p.is_dir() and p.name.startswith("run-")),
                        key=lambda p: p.name, reverse=True):
            f = d / "result.json"
            if not f.is_file():
                continue
            try:
                payload = json.loads(f.read_text())
            except Exception:
                continue
            payload["mtime"] = int(f.stat().st_mtime)
            runs.append(payload)
            if len(runs) >= max(1, min(200, limit)):
                break
    return {"count": len(runs), "runs": runs}


if STATIC.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
else:
    print(f"[startup] warning: {STATIC} is missing, the page will not render")

if __name__ == "__main__":
    import uvicorn
    gone = missing_files()
    if gone:
        print("[startup] warning: the page will load but every run stops with a clear error. Missing: " + "; ".join(gone))
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
