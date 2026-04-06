import os
import cv2
import numpy as np
from PIL import Image

# ── Optional library detection ─────────────────────────────────────────────
try:
    from rembg import remove as rembg_remove, new_session
    HAS_REMBG = True
except ImportError:
    HAS_REMBG = False

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False

try:
    import torch
    import torchvision.transforms as T
    from torchvision import models
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import mediapipe as mp
    HAS_MEDIAPIPE = True
except ImportError:
    HAS_MEDIAPIPE = False


# ── Per-method detectors ───────────────────────────────────────────────────

def detect_rembg(img_bgr: np.ndarray, model_name: str = "u2net_human_seg") -> np.ndarray | None:
    """
    Best overall quality for humans.
    model_name options:
      - 'u2net_human_seg'  ← best for people (use this!)
      - 'u2net'            ← general purpose
      - 'isnet-general-use'← alternative general
    """
    if not HAS_REMBG:
        print("  [rembg] not installed. Run: pip install rembg[gpu] onnxruntime")
        return None
    try:
        session = new_session(model_name)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        result = rembg_remove(pil_img, session=session, alpha_matting=True,
                               alpha_matting_foreground_threshold=240,
                               alpha_matting_background_threshold=10,
                               alpha_matting_erode_size=10)
        # result is RGBA PIL Image
        alpha = np.array(result)[:, :, 3]   # alpha channel = person mask
        return alpha
    except Exception as e:
        print(f"  [rembg] error: {e}")
        return None


def detect_yolo(img_bgr: np.ndarray) -> np.ndarray | None:
    """YOLOv8 segmentation – good when multiple people are present."""
    if not HAS_YOLO:
        print("  [YOLO] not installed. Run: pip install ultralytics")
        return None
    try:
        model = YOLO("yolov8n-seg.pt")          # downloads automatically
        results = model(img_bgr, classes=[0])    # class 0 = person
        if results and results[0].masks is not None:
            masks = results[0].masks.data.cpu().numpy()   # (N, H, W)
            # Merge all person masks with OR
            combined = np.any(masks, axis=0).astype(np.uint8) * 255
            # Resize to original size (YOLO may resize internally)
            combined = cv2.resize(combined,
                                  (img_bgr.shape[1], img_bgr.shape[0]),
                                  interpolation=cv2.INTER_LINEAR)
            return combined
        print("  [YOLO] no person detected")
        return None
    except Exception as e:
        print(f"  [YOLO] error: {e}")
        return None


def detect_mediapipe(img_bgr: np.ndarray) -> np.ndarray | None:
    """MediaPipe Selfie Segmentation – fast, good for single person/selfies."""
    if not HAS_MEDIAPIPE:
        print("  [MediaPipe] not installed. Run: pip install mediapipe")
        return None
    try:
        seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        out = seg.process(img_rgb)
        seg.close()
        if out.segmentation_mask is not None:
            # Use a softer threshold to keep hair/edges
            mask = (out.segmentation_mask * 255).astype(np.uint8)
            return mask
        return None
    except Exception as e:
        print(f"  [MediaPipe] error: {e}")
        return None


def detect_deeplab(img_bgr: np.ndarray) -> np.ndarray | None:
    """DeepLabV3 – decent fallback, no extra install beyond torch/torchvision."""
    if not HAS_TORCH:
        print("  [DeepLab] not installed. Run: pip install torch torchvision")
        return None
    try:
        transform = T.Compose([
            T.ToPILImage(),
            T.Resize(520),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])
        input_t = transform(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).unsqueeze(0)
        model = models.segmentation.deeplabv3_resnet101(weights="DEFAULT").eval()
        with torch.no_grad():
            out = model(input_t)["out"][0]
        # Class 15 = person in PASCAL VOC
        mask = (out.argmax(0) == 15).cpu().numpy().astype(np.uint8) * 255
        mask = cv2.resize(mask, (img_bgr.shape[1], img_bgr.shape[0]),
                          interpolation=cv2.INTER_LINEAR)
        return mask
    except Exception as e:
        print(f"  [DeepLab] error: {e}")
        return None


# ── Mask post-processing ───────────────────────────────────────────────────

def refine_mask(img_bgr: np.ndarray, mask: np.ndarray,
                feather_radius: int = 3) -> np.ndarray:
    """
    Clean up the mask without destroying fine edges (hair, fingers).
    Strategy:
      1. Small closing to fill tiny holes inside the person
      2. NO aggressive opening (that removes hair/fingers)
      3. Guided-filter or bilateral blur for edge smoothness
      4. Light feather for natural blending
    """
    # ── 1. Fill small holes inside person ──────────────────────────────
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)

    # ── 2. Remove isolated specks OUTSIDE person (not touching main blob) ──
    #    Find largest connected component and keep only that (+ smaller ones
    #    that are > 1% of image area to keep hands/feet that may be separate)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 127).astype(np.uint8), connectivity=8)
    
    min_area = img_bgr.shape[0] * img_bgr.shape[1] * 0.005   # 0.5% of image
    clean_mask = np.zeros_like(mask)
    for i in range(1, num_labels):   # skip background (label 0)
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            clean_mask[labels == i] = 255
    mask = clean_mask

    # ── 3. Edge-preserving smoothing ──────────────────────────────────
    mask_f = mask.astype(np.float32) / 255.0
    try:
        # Guided filter: sharpens edges using the colour image as guide
        guide = img_bgr.astype(np.float32) / 255.0
        mask_f = cv2.ximgproc.guidedFilter(guide, mask_f,
                                            radius=10, eps=1e-3)
    except AttributeError:
        # ximgproc not available – use bilateral filter instead
        mask_u8 = (mask_f * 255).astype(np.uint8)
        mask_u8 = cv2.bilateralFilter(mask_u8, d=9,
                                      sigmaColor=75, sigmaSpace=75)
        mask_f = mask_u8.astype(np.float32) / 255.0

    # ── 4. Light feather (natural blend, not a heavy blur) ────────────
    k = feather_radius * 2 + 1          # must be odd
    mask_f = cv2.GaussianBlur(mask_f, (k, k), 0)
    mask_f = np.clip(mask_f, 0, 1)

    return (mask_f * 255).astype(np.uint8)


# ── Core function ──────────────────────────────────────────────────────────

def remove_background(
    image_path: str,
    output_path: str | None = None,
    method: str = "auto",
    background: tuple | str = (255, 255, 255),   # RGB tuple or "transparent"
    save_mask: bool = False,
    feather_radius: int = 3,
) -> str:
    """
    Remove everything except the person from an image.

    Args:
        image_path    : Path to input image.
        output_path   : Where to save result. Auto-generated if None.
        method        : 'auto' | 'rembg' | 'yolo' | 'mediapipe' | 'deeplab'
        background    : RGB tuple (e.g. (255,255,255) for white) or 'transparent'.
                        'transparent' → saves a PNG with alpha channel.
        save_mask     : Also save the binary mask for inspection.
        feather_radius: Edge softness (pixels). 0 = hard edge, 5 = very soft.

    Returns:
        Path of the saved output image.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise ValueError(f"Could not read image: {image_path}")

    h, w = img_bgr.shape[:2]
    print(f"\n→ Input : {image_path}  ({w}×{h})")

    # ── Choose / run detection method ─────────────────────────────────
    order = {
        "auto"      : ["rembg", "yolo", "mediapipe", "deeplab"],
        "rembg"     : ["rembg"],
        "yolo"      : ["yolo"],
        "mediapipe" : ["mediapipe"],
        "deeplab"   : ["deeplab"],
    }.get(method, ["rembg", "yolo", "mediapipe", "deeplab"])

    detectors = {
        "rembg"    : detect_rembg,
        "yolo"     : detect_yolo,
        "mediapipe": detect_mediapipe,
        "deeplab"  : detect_deeplab,
    }

    raw_mask = None
    used_method = None
    for name in order:
        print(f"  Trying {name}…")
        raw_mask = detectors[name](img_bgr)
        if raw_mask is not None:
            used_method = name
            print(f"  ✓ {name} succeeded")
            break

    if raw_mask is None:
        raise RuntimeError(
            "No person detected with any available method.\n"
            "Install at least one of: rembg, ultralytics, mediapipe, torch+torchvision"
        )

    # ── Refine mask ────────────────────────────────────────────────────
    mask = refine_mask(img_bgr, raw_mask, feather_radius=feather_radius)

    # ── Composite ─────────────────────────────────────────────────────
    alpha = mask.astype(np.float32) / 255.0           # (H, W) in [0,1]
    alpha3 = np.stack([alpha, alpha, alpha], axis=2)  # (H, W, 3)

    fg = img_bgr.astype(np.float32)

    if background == "transparent":
        # Save RGBA PNG
        b, g, r = cv2.split(img_bgr)
        result_bgra = cv2.merge([b, g, r, mask])
        ext = ".png"
        encode_params = [cv2.IMWRITE_PNG_COMPRESSION, 6]
        result_to_save = result_bgra
    else:
        # Composite onto solid colour
        bg_rgb = background                   # user passes RGB
        bg_bgr = (bg_rgb[2], bg_rgb[1], bg_rgb[0])   # convert to BGR
        bg = np.full_like(fg, bg_bgr, dtype=np.float32)
        result = (alpha3 * fg + (1 - alpha3) * bg).astype(np.uint8)
        ext = os.path.splitext(image_path)[1].lower() or ".png"
        if ext not in (".jpg", ".jpeg", ".png"):
            ext = ".png"
        encode_params = (
            [cv2.IMWRITE_JPEG_QUALITY, 95] if ext in (".jpg", ".jpeg")
            else [cv2.IMWRITE_PNG_COMPRESSION, 6]
        )
        result_to_save = result

    # ── Output paths ──────────────────────────────────────────────────
    base = os.path.splitext(image_path)[0]
    if output_path is None:
        output_path = f"{base}_nobg{ext}"

    cv2.imwrite(output_path, result_to_save, encode_params)
    print(f"  ✓ Saved : {output_path}  (method={used_method})")

    mask_path = None
    if save_mask:
        mask_path = f"{base}_mask.png"
        cv2.imwrite(mask_path, mask)
        print(f"  ✓ Mask  : {mask_path}")

    return output_path, mask_path


# ── Batch helper ──────────────────────────────────────────────────────────

def batch_remove_background(
    input_folder: str,
    output_folder: str | None = None,
    **kwargs
) -> list[str]:
    """Run remove_background on every image in a folder."""
    if output_folder is None:
        output_folder = os.path.join(input_folder, "nobg_output")
    os.makedirs(output_folder, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    results = []

    for fname in sorted(os.listdir(input_folder)):
        if os.path.splitext(fname)[1].lower() not in exts:
            continue
        in_path = os.path.join(input_folder, fname)
        out_name = os.path.splitext(fname)[0] + "_nobg.png"
        out_path = os.path.join(output_folder, out_name)
        try:
            remove_background(in_path, output_path=out_path, **kwargs)
            results.append(out_path)
        except Exception as e:
            print(f"  ✗ {fname}: {e}")

    print(f"\nDone. {len(results)}/{len(os.listdir(input_folder))} images processed.")
    return results

