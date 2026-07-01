"""VGGT-Omega geometry encoder implementation."""

import importlib
import os
import sys
from pathlib import Path
from typing import List, Optional

import torch

from .base import BaseGeometryEncoder, GeometryEncoderConfig


DEFAULT_VGGT_OMEGA_REPO = Path("/ai/dataset/workspace/wwy/Spatial/3rdParty/vggt-omega")
DEFAULT_VGGT_OMEGA_CHECKPOINT = "vggt_omega_1b_512.pt"


class VGGTOmegaEncoder(BaseGeometryEncoder):
    """VGGT-Omega geometry encoder wrapper."""

    def __init__(self, config: GeometryEncoderConfig):
        super().__init__(config)
        self.reference_frame = config.reference_frame
        self.patch_size = 16
        self.vggt = self._build_model()
        self._freeze_if_needed()

    @staticmethod
    def _import_model_class():
        try:
            module = importlib.import_module("vggt_omega.models")
        except ImportError:
            repo_path = Path(os.environ.get("VGGT_OMEGA_REPO", DEFAULT_VGGT_OMEGA_REPO))
            if repo_path.exists():
                repo_str = str(repo_path)
                if repo_str not in sys.path:
                    sys.path.insert(0, repo_str)
            module = importlib.import_module("vggt_omega.models")
        return module.VGGTOmega

    def _build_model(self):
        VGGTOmega = self._import_model_class()
        return VGGTOmega(enable_camera=False, enable_depth=False, enable_alignment=False)

    @staticmethod
    def _resolve_checkpoint_path(model_path: str) -> Path:
        path = Path(model_path)
        if path.is_dir():
            path = path / DEFAULT_VGGT_OMEGA_CHECKPOINT
        if not path.is_file():
            raise FileNotFoundError(f"VGGT-Omega checkpoint not found: {path}")
        return path

    def _freeze_if_needed(self) -> None:
        if self.freeze_encoder:
            for param in self.vggt.parameters():
                param.requires_grad = False

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images using VGGT-Omega and return the default final feature set."""
        return self.encode_layers(images, layer_indices=[-1])[-1]

    def encode_layers(
        self,
        images: torch.Tensor,
        layer_indices: Optional[List[int]] = None,
        spatial_merge_size: int = 1,
        include_camera_token: bool = False,
        include_register_token: bool = False,
        register_token_only: bool = False,
    ):
        """Encode images and return features from specific aggregator layers."""
        self.vggt.eval()
        images = self._apply_reference_frame_transform(images)

        if layer_indices is None:
            layer_indices = [-1]
        layer_indices = [self._normalize_layer_index(idx) for idx in layer_indices]

        aggregator = self.vggt.aggregator
        old_cached_layer_indices = getattr(aggregator, "cached_layer_indices", None)
        aggregator.cached_layer_indices = set(layer_indices)

        dtype = self._autocast_dtype(images)
        device_type = images.device.type
        autocast_enabled = device_type == "cuda"
        try:
            with torch.no_grad():
                with torch.autocast(device_type=device_type, dtype=dtype, enabled=autocast_enabled):
                    aggregated_tokens_list, patch_start_idx = aggregator(images[None])
        finally:
            if old_cached_layer_indices is not None:
                aggregator.cached_layer_indices = old_cached_layer_indices

        n_image, _, height, width = images.shape
        h_patch = height // self.patch_size
        w_patch = width // self.patch_size
        spatial_merge_size = spatial_merge_size if spatial_merge_size and spatial_merge_size > 0 else 2

        tensor_features = []
        for idx in layer_indices:
            tokens = aggregated_tokens_list[idx]
            if tokens is None:
                raise ValueError(f"VGGT-Omega did not cache requested aggregator layer {idx}.")
            tokens = tokens[0]
            tokens = self._apply_inverse_reference_frame_transform(tokens)
            patch_tokens = tokens[:, patch_start_idx:]
            camera_token = tokens[:, 0:1]
            register_tokens = tokens[:, 1:patch_start_idx]

            if register_token_only:
                tensor_features.append(register_tokens.to(dtype).contiguous())
                continue

            patch_grid = patch_tokens.reshape(n_image, h_patch, w_patch, -1)
            trimmed_h = (h_patch // spatial_merge_size) * spatial_merge_size or h_patch
            trimmed_w = (w_patch // spatial_merge_size) * spatial_merge_size or w_patch
            patch_grid = patch_grid[:, :trimmed_h, :trimmed_w, :]
            patch_grid = patch_grid.reshape(
                n_image,
                trimmed_h // spatial_merge_size,
                spatial_merge_size,
                trimmed_w // spatial_merge_size,
                spatial_merge_size,
                -1,
            )
            patch_grid = patch_grid.permute(0, 1, 3, 2, 4, 5)
            patch_tokens = patch_grid.reshape(n_image, trimmed_h * trimmed_w, -1)

            prefix_tokens = []
            if include_camera_token:
                prefix_tokens.append(camera_token)
            if include_register_token:
                prefix_tokens.append(register_tokens)
            if prefix_tokens:
                geo_feature = torch.cat([*prefix_tokens, patch_tokens], dim=1)
            else:
                geo_feature = patch_tokens
            tensor_features.append(geo_feature.to(dtype).contiguous())

        return tensor_features

    def get_feature_dim(self) -> int:
        """Get VGGT-Omega feature dimension."""
        return 2048

    def get_num_layers(self) -> int:
        """Get the number of VGGT-Omega aggregator feature layers."""
        return int(getattr(self.vggt.aggregator, "depth", 0))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Forward pass for compatibility."""
        return self.encode(images)

    def load_model(self, model_path: str) -> None:
        """Load pretrained VGGT-Omega model."""
        checkpoint_path = self._resolve_checkpoint_path(model_path)
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        elif isinstance(state_dict, dict) and "model" in state_dict:
            state_dict = state_dict["model"]
        incompatible = self.vggt.load_state_dict(state_dict, strict=False)
        missing_aggregator_keys = [
            key for key in incompatible.missing_keys if key.startswith("aggregator.")
        ]
        if missing_aggregator_keys:
            preview = ", ".join(missing_aggregator_keys[:5])
            raise RuntimeError(
                f"VGGT-Omega checkpoint is missing aggregator weights: {preview}"
            )
        self._freeze_if_needed()

    def _normalize_layer_index(self, layer_idx) -> int:
        num_layers = self.get_num_layers()
        layer_idx = int(layer_idx)
        if layer_idx < 0:
            layer_idx += num_layers
        if layer_idx < 0 or layer_idx >= num_layers:
            raise ValueError(f"VGGT-Omega layer index {layer_idx} is out of range for {num_layers} layers.")
        return layer_idx

    @staticmethod
    def _autocast_dtype(images: torch.Tensor) -> torch.dtype:
        if images.device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32

    def _apply_reference_frame_transform(self, images: torch.Tensor) -> torch.Tensor:
        if self.reference_frame != "first":
            return torch.flip(images, dims=(0,))
        return images

    def _apply_inverse_reference_frame_transform(self, features: torch.Tensor) -> torch.Tensor:
        if self.reference_frame != "first":
            return torch.flip(features, dims=(0,))
        return features
