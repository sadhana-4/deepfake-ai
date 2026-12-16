"""Single-image educational face-swap triage, not an authenticity verifier."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
import urllib.request
import warnings

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "deepfakeguard_v2.onnx"
REVISION = "1ad78199be614e8aa1a3c32535127f246eaaf250"
MODEL_URL = f"https://huggingface.co/Samson5827/deepfakeguard-v2/resolve/{REVISION}/{MODEL.name}"
MODEL_HASH = "87facafa6ff2752f9e4d463ee22a43c369efa7e247eb627886f2b42c50ee9212"
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000


def verify(path):
    if not path.is_file():
        raise ValueError("Model missing. Run: python detector.py --download")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != MODEL_HASH:
            raise ValueError("Model file failed its checksum. Delete it and download again.")


def download_model():
    if MODEL.exists():
        verify(MODEL)
        return MODEL
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    partial = MODEL.with_suffix(".partial")
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=60) as response, partial.open("wb") as f:
            shutil.copyfileobj(response, f)
        verify(partial)
        partial.replace(MODEL)
    finally:
        partial.unlink(missing_ok=True)
    return MODEL


def load_image(data):
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Provide a non-empty image no larger than 10 MiB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as image:
                if image.format not in {"JPEG", "PNG", "WEBP"}:
                    raise ValueError("Use a JPEG, PNG, or WebP image.")
                if image.width * image.height > MAX_PIXELS:
                    raise ValueError("The image exceeds the 20-megapixel limit.")
                return np.ascontiguousarray(ImageOps.exif_transpose(image).convert("RGB"))
    except (UnidentifiedImageError, Image.DecompressionBombError,
            Image.DecompressionBombWarning, OSError) as exc:
        raise ValueError("The file is not a readable JPEG, PNG, or WebP image.") from exc


def face_crop(rgb):
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if cascade.empty():
        raise RuntimeError("OpenCV's face detector could not be loaded.")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Limit detector size for speed, but crop from the original image.
    scale = min(1.0, 900 / max(gray.shape))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    faces = cascade.detectMultiScale(small, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    if not len(faces):
        return None, 0
    x, y, w, h = (round(k / scale) for k in max(faces, key=lambda box: int(box[2]) * int(box[3])))
    margin = round(0.18 * max(w, h))
    height, width = rgb.shape[:2]
    return rgb[max(0, y-margin):min(height, y+h+margin),
               max(0, x-margin):min(width, x+w+margin)], len(faces)


@dataclass(frozen=True)
class Result:
    assessment: str
    faces_detected: int
    model_score_real: float | None
    model_score_face_swap: float | None


def assessment(p_real):
    if not 0 <= p_real <= 1:
        raise ValueError("Model output was not a valid score.")
    if p_real <= 0.35:
        return "Possible face swap"
    if p_real >= 0.65:
        return "Leans toward unmanipulated"
    return "Inconclusive"


def session(path=MODEL):
    verify(path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def analyze(crop, faces, model_session=None):
    if crop is None:
        return Result("No frontal face detected", 0, None, None)
    model_session = model_session if model_session is not None else session()
    size = (224, 224)
    tensor = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)[None].astype(np.float32)
    inp = model_session.get_inputs()[0]
    raw = np.asarray(model_session.run(None, {inp.name: tensor})[0])
    if raw.size != 1:
        raise ValueError("Unexpected output shape from model.")
    p_real = float(raw.reshape(-1)[0])
    return Result(assessment(p_real), faces, p_real, 1 - p_real)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="?", help="JPEG, PNG, or WebP to analyze")
    parser.add_argument("--download", action="store_true", help="Download and verify the public model")
    args = parser.parse_args()
    if not (args.download or args.image):
        parser.error("supply an image or --download")
    try:
        if args.download:
            print(f"Model ready: {download_model().name}")
        if args.image:
            with args.image.open("rb") as stream:
                rgb = load_image(stream.read(MAX_BYTES + 1))
            crop, count = face_crop(rgb)
            out = asdict(analyze(crop, count))
            out["warning"] = "Research demo only. The scores are not proof of authenticity."
            print(json.dumps(out, indent=2, allow_nan=False))
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
