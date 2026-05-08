from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Optional

import torch
import torch.nn.functional as F


@dataclass
class SnapKVConfig:
    

    max_capacity: int = 512
    window_size: int = 64
    kernel_size: int = 7
    pooling: str = "avgpool"
    compress_interval: int = 0

    def __post_init__(self) -> None:
        if self.max_capacity <= 0:
            raise ValueError("max_capacity must be positive")
        if self.window_size <= 0:
            raise ValueError("window_size must be positive")
        if self.window_size > self.max_capacity:
            raise ValueError("window_size cannot be larger than max_capacity")
        if self.kernel_size <= 0 or self.kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd number")
        if self.compress_interval < 0:
            raise ValueError("compress_interval must be non-negative; 0 disables decode recompression")
        if self.pooling not in {"avgpool", "maxpool", "none"}:
            raise ValueError("pooling must be one of: avgpool, maxpool, none")


class CudaTimer:
   

    def __init__(self, device: torch.device) -> None:
        self.device = device

    def __enter__(self) -> "CudaTimer":
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.start = perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.elapsed = perf_counter() - self.start


class SnapKVCompressor:

    def __init__(self, config: SnapKVConfig) -> None:
        self.config = config

    @torch.no_grad()
    def compress(self, cache, attentions: Optional[tuple[torch.Tensor, ...]] = None) -> int:
        

        if cache is None or not hasattr(cache, "layers") or not cache.layers:
            return 0

        first_layer = cache.layers[0]
        if not getattr(first_layer, "is_initialized", False) or first_layer.keys.numel() == 0:
            return 0

        seq_len = first_layer.keys.shape[-2]
        if seq_len <= self.config.max_capacity:
            return seq_len

        for layer_idx, layer in enumerate(cache.layers):
            if not getattr(layer, "is_initialized", False) or layer.keys.numel() == 0:
                continue

            attn = None
            if attentions is not None and layer_idx < len(attentions):
                attn = attentions[layer_idx]
            keep_idx = self._select_indices(layer.keys, attn)
            layer.keys = self._gather_positions(layer.keys, keep_idx)
            layer.values = self._gather_positions(layer.values, keep_idx)

        return min(seq_len, self.config.max_capacity)

    @torch.no_grad()
    def compress_recent(self, cache) -> int:
        

        if cache is None or not hasattr(cache, "layers") or not cache.layers:
            return 0

        first_layer = cache.layers[0]
        if not getattr(first_layer, "is_initialized", False) or first_layer.keys.numel() == 0:
            return 0

        seq_len = first_layer.keys.shape[-2]
        if seq_len <= self.config.max_capacity:
            return seq_len

        start = seq_len - self.config.max_capacity
        for layer in cache.layers:
            if not getattr(layer, "is_initialized", False) or layer.keys.numel() == 0:
                continue
            layer.keys = layer.keys[..., start:, :].contiguous()
            layer.values = layer.values[..., start:, :].contiguous()

        return self.config.max_capacity

    def _select_indices(self, keys: torch.Tensor, attn: Optional[torch.Tensor]) -> torch.Tensor:
        batch, heads, seq_len, _ = keys.shape
        device = keys.device
        recent = min(self.config.window_size, seq_len)
        prefix_len = seq_len - recent
        topk = max(self.config.max_capacity - recent, 0)

        recent_idx = torch.arange(prefix_len, seq_len, device=device)
        recent_idx = recent_idx.view(1, 1, recent).expand(batch, heads, recent)

        if topk == 0 or prefix_len <= 0:
            return recent_idx

        topk = min(topk, prefix_len)
        scores = self._importance_scores(keys, attn, prefix_len)
        prefix_idx = torch.topk(scores, k=topk, dim=-1, largest=True).indices
        prefix_idx = prefix_idx.sort(dim=-1).values
        return torch.cat([prefix_idx, recent_idx], dim=-1)

    def _importance_scores(
        self,
        keys: torch.Tensor,
        attn: Optional[torch.Tensor],
        prefix_len: int,
    ) -> torch.Tensor:
        if attn is None:
            
            return keys[..., :prefix_len, :].float().pow(2).mean(dim=-1)

        obs = min(self.config.window_size, attn.shape[-2])
        scores = attn[..., -obs:, :prefix_len].float().mean(dim=-2)
        if self.config.pooling == "none" or prefix_len <= 1:
            return scores

        pad = self.config.kernel_size // 2
        flat = scores.reshape(-1, 1, prefix_len)
        if self.config.pooling == "avgpool":
            pooled = F.avg_pool1d(flat, kernel_size=self.config.kernel_size, stride=1, padding=pad)
        else:
            pooled = F.max_pool1d(flat, kernel_size=self.config.kernel_size, stride=1, padding=pad)
        return pooled.reshape_as(scores)

    @staticmethod
    def _gather_positions(tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        gather_idx = indices.unsqueeze(-1).expand(*indices.shape, tensor.shape[-1])
        return torch.gather(tensor, dim=-2, index=gather_idx).contiguous()


class FlopEstimator:
    

    def __init__(self, model_config) -> None:
        self.layers = int(model_config.num_hidden_layers)
        self.hidden = int(model_config.hidden_size)
        self.intermediate = int(model_config.intermediate_size)
        self.vocab = int(model_config.vocab_size)
        self.total = 0.0
        self.tokens = 0

    def add_forward(self, query_len: int, kv_len: int, batch_size: int = 1) -> None:
        q = int(query_len)
        k = int(kv_len)
        b = int(batch_size)
        h = self.hidden

        qkv_and_out = 8.0 * b * q * h * h
        mlp = 4.0 * b * q * h * self.intermediate
        attention = 4.0 * b * q * k * h
        lm_head = 2.0 * b * q * h * self.vocab

        self.total += self.layers * (qkv_and_out + mlp + attention) + lm_head
        self.tokens += b * q

    @property
    def average(self) -> float:
        return self.total / max(self.tokens, 1)
