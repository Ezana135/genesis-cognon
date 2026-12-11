"""Bounded local image observations and acquired visual exemplars.

The supplied histogram/layout features do not contain object labels or a scene
caption model. Labels are taught evidence; distance is not a probability.
"""
from __future__ import annotations

import base64
from io import BytesIO
from typing import Any
import hashlib
import math
import uuid

MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
MIME_FORMATS = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}


def decode_observation(data_base64: str, mime_type: str) -> tuple[bytes, dict[str, Any]]:
    if mime_type not in MIME_FORMATS:
        raise ValueError("supported images: PNG, JPEG, WebP")
    if not isinstance(data_base64, str) or len(data_base64) > ((MAX_IMAGE_BYTES + 2) // 3) * 4:
        raise ValueError("image exceeds 5 MiB input budget")
    try:
        raw = base64.b64decode(data_base64, validate=True)
    except (ValueError, TypeError):
        raise ValueError("invalid image base64") from None
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("empty or oversized image")
    from PIL import Image, ImageOps, UnidentifiedImageError
    try:
        with Image.open(BytesIO(raw)) as source:
            if source.format != MIME_FORMATS[mime_type]:
                raise ValueError("image MIME type does not match its bytes")
            width, height = source.size
            if width < 1 or height < 1 or width * height > MAX_IMAGE_PIXELS:
                raise ValueError("decoded image dimensions exceed the pixel budget")
            if getattr(source, "n_frames", 1) != 1:
                raise ValueError("use a single image, not an animated file")
            source.load()
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((128, 128), Image.Resampling.LANCZOS)
            pixels = list(image.get_flattened_data() if hasattr(image, "get_flattened_data") else image.getdata())
            n = len(pixels)
            mean = [sum(p[channel] for p in pixels) / n for channel in range(3)]
            histogram = []
            for channel in range(3):
                bins = [0] * 8
                for pixel in pixels:
                    bins[min(7, pixel[channel] // 32)] += 1
                histogram.extend(value / n for value in bins)
            # Low-resolution spatial layout; aspect ratio is kept independently.
            small = image.resize((4, 4), Image.Resampling.BILINEAR)
            layout = [sum(pixel) / (3 * 255) for pixel in (
                small.get_flattened_data() if hasattr(small, "get_flattened_data") else small.getdata())]
            descriptor = histogram + layout + [min(4.0, width / height) / 4]
            return raw, {"content_hash": hashlib.sha256(raw).hexdigest(),
                "mime_type": mime_type, "size_bytes": len(raw),
                "width": width, "height": height, "working_size": list(image.size),
                "mean_rgb": [round(v, 3) for v in mean],
                "descriptor": [round(v, 8) for v in descriptor],
                "feature_version": "rgb8-layout4-aspect-v1",
                "supplied_features": ["RGB histograms", "4x4 luminance layout", "aspect ratio"],
                "scope": "taught_visual_exemplar_similarity"}
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("image could not be decoded safely") from exc


class ImageLibrary:
    def __init__(self, payload: dict | None = None) -> None:
        self.examples = list((payload or {}).get("examples", []))
        self.threshold = float((payload or {}).get("threshold", 0.16))
        self.margin = float((payload or {}).get("margin", 0.02))

    def to_dict(self) -> dict:
        return {"examples": self.examples, "threshold": self.threshold, "margin": self.margin,
                "metric": "root_mean_square_feature_distance", "threshold_origin": "supplied_development_default"}

    def teach(self, label: str, observation: dict, evidence_id: str, positive: bool = True) -> dict:
        label = label.strip()
        if not label or len(label) > 120:
            raise ValueError("image label must be 1–120 characters")
        for example in self.examples:
            if example["label"].casefold() == label.casefold() and example["content_hash"] == observation["content_hash"] and example["positive"] == positive:
                return {**example, "created": False}
        example = {"example_id": "image_" + uuid.uuid4().hex, "label": label,
                   "evidence_id": evidence_id, "positive": bool(positive),
                   "content_hash": observation["content_hash"], "descriptor": observation["descriptor"],
                   "feature_version": observation["feature_version"]}
        self.examples.append(example)
        return {**example, "created": True}

    def recognize(self, observation: dict) -> dict:
        descriptor = observation["descriptor"]
        positives, negatives = {}, {}
        for example in self.examples:
            if example.get("feature_version") != observation["feature_version"] or len(example["descriptor"]) != len(descriptor):
                continue
            distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(descriptor, example["descriptor"])) / len(descriptor))
            target = positives if example["positive"] else negatives
            label = example["label"].casefold()
            if label not in target or distance < target[label]["distance"]:
                target[label] = {"label": example["label"], "distance": distance,
                                 "example_id": example["example_id"], "evidence_id": example["evidence_id"]}
        candidates = sorted((p for label, p in positives.items()
            if label not in negatives or p["distance"] < negatives[label]["distance"]), key=lambda p: p["distance"])
        result = {"status": "unknown", "label": None, "candidates": candidates[:5],
                  "scope": "taught_visual_exemplar_similarity", "distance_is_probability": False,
                  "threshold": self.threshold, "threshold_origin": "supplied_development_default"}
        if not candidates or candidates[0]["distance"] > self.threshold:
            return result
        if len(candidates) > 1 and candidates[1]["distance"] - candidates[0]["distance"] < self.margin:
            return {**result, "status": "ambiguous"}
        return {**result, "status": "matched_example", **candidates[0]}
