"""Optional ViT learned-representation adapters and row flattening."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Literal, Optional

import numpy as np


@dataclass(frozen=True)
class ViTOutputs:
    """Container for ViT embedding tensors."""

    cls_embeddings: np.ndarray
    patch_tokens: Optional[np.ndarray]


ViTFeatureSet = Literal["cls", "cls_patch_mean", "cls_patch_mean_std"]


class ViTEmbeddingExtractor:
    """Helper class to compute embeddings from a ViT backbone."""

    def __init__(
        self,
        model_name: str = "google/vit-base-patch16-224-in21k",
        *,
        device: str = "cpu",
        return_patch_tokens: bool = False,
    ) -> None:
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - handled at runtime
            raise ImportError(
                "Torch is required for ViT embeddings. Install with `pip install torch`."
            ) from exc
        try:
            from transformers import ViTImageProcessor, ViTModel
        except ImportError as exc:  # pragma: no cover - handled at runtime
            raise ImportError(
                "Hugging Face transformers is required. Install with `pip install transformers`."
            ) from exc

        self._torch = torch
        self.model_name = model_name
        requested_device = torch.device(device)
        if requested_device.type == "cuda" and not torch.cuda.is_available():
            requested_device = torch.device("cpu")
        self.device = requested_device

        self.model = self._load_from_pretrained(ViTModel, self.model_name)
        self.model.eval()
        self.model.to(self.device)

        self.processor = self._load_from_pretrained(ViTImageProcessor, self.model_name)
        self.return_patch_tokens = return_patch_tokens

    @staticmethod
    def _load_from_pretrained(loader, model_name: str):
        try:
            return loader.from_pretrained(model_name, local_files_only=True)
        except Exception:
            return loader.from_pretrained(model_name)

    def embed_batch(self, images: Iterable) -> ViTOutputs:
        """Embed a batch of PIL images."""

        image_list: List = list(images)
        if not image_list:
            raise ValueError("embed_batch requires at least one image.")

        inputs = self.processor(images=image_list, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)

        with self._torch.no_grad():
            outputs = self.model(pixel_values)

        cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        patch_tokens = None
        if self.return_patch_tokens:
            patch_tokens = outputs.last_hidden_state[:, 1:, :].cpu().numpy()

        return ViTOutputs(
            cls_embeddings=cls_embeddings,
            patch_tokens=patch_tokens,
        )

    def embed_single(self, image) -> ViTOutputs:
        """Embed a single PIL image."""

        return self.embed_batch([image])


def _validate_three_channel_image(image: np.ndarray) -> None:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected three-channel image, got shape {image.shape}")


def scale_rgb_preserve_channel_balance(image: np.ndarray) -> np.ndarray:
    """Scale RGB-like data jointly so channel ratios are preserved."""

    _validate_three_channel_image(image)
    if image.dtype == np.uint8:
        return np.ascontiguousarray(image)

    finite = np.isfinite(image)
    if not np.any(finite):
        return np.zeros_like(image, dtype=np.uint8)
    values = image[finite].astype(np.float32)
    low, high = np.percentile(values, (1.0, 99.0))
    if np.isclose(high, low):
        return np.zeros_like(image, dtype=np.uint8)
    scaled = ((np.clip(image, low, high) - low) / (high - low) * 255.0).astype(np.uint8)
    scaled[~finite] = 0
    return np.ascontiguousarray(scaled)


def bgr_array_to_pil(image: np.ndarray):
    """Convert an OpenCV-style BGR/BGRA array to a PIL RGB image."""

    from PIL import Image

    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError(
            f"Expected BGR image with at least three channels, got shape {image.shape}"
        )
    rgb = image[:, :, :3][:, :, ::-1]
    return Image.fromarray(scale_rgb_preserve_channel_balance(rgb), mode="RGB")


def ms_g_nir_r_to_pil(image: np.ndarray):
    """Convert a G/R/RE/NIR multispectral cube to fixed G/NIR/R pseudo-RGB."""

    from PIL import Image

    if image.ndim != 3 or image.shape[2] != 4:
        raise ValueError(
            f"Expected G/R/RE/NIR image with four bands, got shape {image.shape}"
        )
    pseudo_rgb = np.stack([image[:, :, 0], image[:, :, 3], image[:, :, 1]], axis=2)
    return Image.fromarray(scale_rgb_preserve_channel_balance(pseudo_rgb), mode="RGB")


def _require_patch_tokens(outputs: ViTOutputs, feature_set: str) -> np.ndarray:
    if outputs.patch_tokens is None:
        raise ValueError(
            f"Patch tokens are required for ViT feature set '{feature_set}'. "
            "Initialize ViTEmbeddingExtractor with return_patch_tokens=True."
        )
    return outputs.patch_tokens


def vit_outputs_to_rows(
    outputs: ViTOutputs,
    *,
    prefix: str = "learned_representations_rgb_vit",
    feature_set: ViTFeatureSet = "cls",
) -> List[dict]:
    """Flatten ViT outputs into scalar rows for the selected feature set."""

    if feature_set not in {"cls", "cls_patch_mean", "cls_patch_mean_std"}:
        raise ValueError(f"Unknown ViT feature set: {feature_set}")

    patch_mean = None
    patch_std = None
    if feature_set in {"cls_patch_mean", "cls_patch_mean_std"}:
        patch_tokens = _require_patch_tokens(outputs, feature_set)
        patch_mean = patch_tokens.mean(axis=1)
        if feature_set == "cls_patch_mean_std":
            patch_std = patch_tokens.std(axis=1)

    rows: List[dict] = []
    for idx in range(outputs.cls_embeddings.shape[0]):
        row = {
            f"{prefix}_cls_{dim:03d}": float(value)
            for dim, value in enumerate(outputs.cls_embeddings[idx])
        }
        if patch_mean is not None:
            row.update(
                {
                    f"{prefix}_patch_mean_{dim:03d}": float(value)
                    for dim, value in enumerate(patch_mean[idx])
                }
            )
        if patch_std is not None:
            row.update(
                {
                    f"{prefix}_patch_std_{dim:03d}": float(value)
                    for dim, value in enumerate(patch_std[idx])
                }
            )
        rows.append(row)
    return rows


__all__ = [
    "ViTEmbeddingExtractor",
    "ViTFeatureSet",
    "ViTOutputs",
    "bgr_array_to_pil",
    "ms_g_nir_r_to_pil",
    "scale_rgb_preserve_channel_balance",
    "vit_outputs_to_rows",
]
