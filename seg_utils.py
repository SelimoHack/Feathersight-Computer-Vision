"""Segmentation helpers (copied from Part B). Needs: torch, segmentation_models_pytorch, numpy, Pillow."""
from typing import Any, Optional
import numpy as np
from PIL import Image

CLASS_NAMES = ["background", "bird", "cat", "dog"]
NUM_CLASSES = 4
DEFAULT_ENCODER = "resnet34"


def build_model(encoder_name: str = DEFAULT_ENCODER, encoder_weights: Optional[str] = "imagenet"):
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder_name=encoder_name, encoder_weights=encoder_weights,
                    in_channels=3, classes=NUM_CLASSES, activation=None)


def load_model(checkpoint_path, device=None):
    import torch
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    metadata = checkpoint["metadata"]
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(metadata["encoder_name"], encoder_weights=None)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, metadata, torch.device(device)


def predict_mask(model, image: Any, metadata: dict, device: Any = "cpu", input_color: str = "RGB") -> np.ndarray:
    """Returns an HxW uint8 class-ID mask (0..3) at the ORIGINAL image size."""
    import torch
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as TF

    if isinstance(image, Image.Image):
        pil = image.convert("RGB")
    else:
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError("image array must have shape HxWx3")
        if input_color.upper() == "RGB":
            pil = Image.fromarray(array.astype(np.uint8))
        elif input_color.upper() == "BGR":
            pil = Image.fromarray(array[..., ::-1].astype(np.uint8))
        else:
            raise ValueError("input_color must be RGB or BGR")

    original_size = pil.size
    size = int(metadata["image_size"])
    pil = TF.resize(pil, [size, size], interpolation=InterpolationMode.BILINEAR)
    x = TF.normalize(TF.to_tensor(pil), metadata["mean"], metadata["std"]).unsqueeze(0).to(device)
    with torch.inference_mode():
        mask = model(x).argmax(dim=1)[0].byte().cpu().numpy()
    return np.asarray(Image.fromarray(mask).resize(original_size, Image.Resampling.NEAREST), dtype=np.uint8)


def apply_mask(image: Any, pred_mask: Any, class_id: int) -> np.ndarray:
    """Keeps pixels of `class_id` (1 bird, 2 cat, 3 dog) and zeroes everything else (black background)."""
    if class_id not in (1, 2, 3):
        raise ValueError("class_id must be 1 (bird), 2 (cat), or 3 (dog)")
    pixels = np.asarray(image.convert("RGB") if isinstance(image, Image.Image) else image)
    mask = np.asarray(pred_mask)
    if mask.ndim == 3:
        if mask.shape[-1] == 1:
            mask = mask[..., 0]
        else:
            raise ValueError("pred_mask must be a 2D class-ID mask")
    if pixels.ndim not in (2, 3):
        raise ValueError("image must be HxW or HxWxC")
    if mask.shape != pixels.shape[:2]:
        mask = np.asarray(Image.fromarray(mask.astype(np.uint8)).resize(
            (pixels.shape[1], pixels.shape[0]), Image.Resampling.NEAREST))
    keep = mask == class_id
    if pixels.ndim == 3:
        keep = keep[..., None]
    return np.where(keep, pixels, 0).astype(pixels.dtype, copy=False)