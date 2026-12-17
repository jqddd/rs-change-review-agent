"""Shared offline DINOv2-S features for experiments 5 and 6."""

from dataclasses import dataclass
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path

import numpy as np

DINO_WEIGHT_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
DINO_CONFIG_SHA256 = "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d"


def _unit_rows(rows):
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim != 2 or not rows.shape[0] or not rows.shape[1]:
        raise ValueError("expected nonempty rows of feature vectors")
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("expected finite, nonzero feature vectors")
    return rows / norms


def _pair_encoder(model, torch):
    from PIL import Image

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def encode(before, after):
        images = []
        for image in (before, after):
            if (
                not isinstance(image, np.ndarray) or image.dtype != np.uint8
                or image.ndim != 3 or image.shape[2] != 3
                or not min(image.shape[:2])
            ):
                raise ValueError("expected nonempty RGB uint8 HWC image")
            resized = Image.fromarray(image).resize((224, 224), Image.Resampling.BICUBIC)
            images.append((np.asarray(resized, dtype=np.float32) / 255 - mean) / std)
        batch = torch.from_numpy(np.stack(images).transpose(0, 3, 1, 2)).contiguous()
        with torch.inference_mode():
            tokens = model(pixel_values=batch).last_hidden_state[:, 0]
            if tuple(tokens.shape) != (2, 384):
                raise ValueError("expected two 384-dimensional DINOv2-S CLS tokens")
            vectors = _unit_rows(tokens.cpu().numpy())
        return vectors.reshape(-1) / np.sqrt(2)

    return encode


def make_encoder(weights, source, *, verify_official=False):
    """Read the local facebook/dinov2-small config and safetensors checkpoint."""
    weights = Path(weights).resolve()
    source = Path(source).resolve()
    config_path = source / "config.json" if source.is_dir() else source
    if not weights.is_file():
        raise FileNotFoundError(f"DINOv2-S checkpoint missing: {weights}")
    if not config_path.is_file():
        raise FileNotFoundError(f"DINOv2-S config missing: {config_path}")
    if weights.suffix != ".safetensors" or config_path.suffix != ".json":
        raise ValueError("expected a safetensors checkpoint and a JSON config")

    config_bytes = config_path.read_bytes()
    if verify_official and sha256(config_bytes).hexdigest() != DINO_CONFIG_SHA256:
        raise ValueError("frozen DINOv2-S config SHA-256 mismatch")
    weight_bytes = weights.read_bytes()
    if verify_official and sha256(weight_bytes).hexdigest() != DINO_WEIGHT_SHA256:
        raise ValueError("frozen DINOv2-S weight SHA-256 mismatch")

    import torch
    from safetensors.torch import load
    from transformers.models.dinov2.configuration_dinov2 import Dinov2Config
    from transformers.models.dinov2.modeling_dinov2 import Dinov2Model

    config = Dinov2Config.from_dict(json.loads(config_bytes))
    architecture = (
        config.model_type, config.patch_size, config.hidden_size,
        config.num_hidden_layers, config.num_attention_heads,
    )
    if architecture != ("dinov2", 14, 384, 12, 6):
        raise ValueError("config is not DINOv2 ViT-S/14")
    model = Dinov2Model(config)
    model.load_state_dict(load(weight_bytes), strict=True)
    return _pair_encoder(model.cpu().eval(), torch)


@dataclass(frozen=True)
class DomainFeatures:
    references: np.ndarray
    centers: np.ndarray
    center_sizes: np.ndarray


def _cluster(references):
    _, unique_indices = np.unique(references, axis=0, return_index=True)
    seeds = references[np.sort(unique_indices)]
    count = min(3, isqrt(len(references)), len(seeds))
    centers = seeds[[0]]
    selected = [0]
    while len(centers) < count:
        similarities = np.max(seeds @ centers.T, axis=1)
        similarities[selected] = np.inf
        index = int(np.argmin(similarities))
        selected.append(index)
        centers = seeds[selected]

    for _ in range(100):
        labels = np.argmax(references @ centers.T, axis=1)
        updated = centers.copy()
        for index in range(len(centers)):
            total = references[labels == index].sum(axis=0)
            norm = np.linalg.norm(total)
            if norm:
                updated[index] = total / norm
        if np.array_equal(labels, np.argmax(references @ updated.T, axis=1)):
            sizes = np.bincount(labels, minlength=count)
            return updated[sizes > 0], sizes[sizes > 0]
        centers = updated
    raise RuntimeError("DINOv2 spherical clustering did not stabilize in 100 iterations")


def fit_domains(reference_vectors_by_domain):
    """Fit each domain separately. Preserve a stable reference order for ties."""
    domains = {}
    for domain, vectors in reference_vectors_by_domain.items():
        if isinstance(vectors, DomainFeatures):
            domains[domain] = vectors
            continue
        references = _unit_rows(vectors)
        centers, center_sizes = _cluster(references)
        domains[domain] = DomainFeatures(references, centers, center_sizes)
    return domains


def _distance(query, candidates):
    similarities = np.clip(candidates @ query, -1, 1)
    index = int(np.argmax(similarities))
    return index, float(similarities[index])


def compute_distances(query_vector, reference_vectors_by_domain):
    """Return every domain's cosine distances. Smaller distances rank first."""
    query = _unit_rows(np.asarray(query_vector)[None])[0]
    results = {}
    for domain, fitted in fit_domains(reference_vectors_by_domain).items():
        if fitted.references.shape[1] != len(query):
            raise ValueError(f"query and reference dimensions differ for {domain}")
        ref, ref_similarity = _distance(query, fitted.references)
        center, center_similarity = _distance(query, fitted.centers)
        results[domain] = {
            "exp5": {
                "distance": 1 - ref_similarity,
                "components": {
                    "cosine_similarity": ref_similarity, "reference_index": ref,
                    "reference_count": len(fitted.references),
                },
            },
            "exp6": {
                "distance": 1 - center_similarity,
                "components": {
                    "cosine_similarity": center_similarity, "center_index": center,
                    "center_size": int(fitted.center_sizes[center]),
                    "center_count": len(fitted.centers),
                },
            },
        }
    return results
