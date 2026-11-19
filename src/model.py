"""RecoFoundation Transformer v1 with multi-signal events and sliding window attention."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

# Prevent src/tokenize.py from shadowing Python's standard-library tokenize module.
_script_dir = Path(__file__).resolve().parent
_repo_root = _script_dir.parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _script_dir]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

NUM_RATINGS = 10  # 0.5 to 5.0 in 0.5 steps; index 0 is padding (rating 0.0).
NUM_GAP_BUCKETS = 5  # Bucket IDs 0..4 from src/tokenize.py.

DEFAULT_EMBED_DIM = 256
DEFAULT_MAX_LEN = 500
# 6 layers with 4 * 256 FFN yields 19,987,456 trainable parameters (just under 20M).
# Adjusted once to 7 layers (20,777,216 trainable parameters) to sit within 20M-50M.
DEFAULT_NUM_LAYERS = 7
DEFAULT_NUM_HEADS = 8
DEFAULT_WINDOW_SIZE = 128
DEFAULT_DROPOUT = 0.2


def ratings_to_ids(ratings: torch.Tensor) -> torch.Tensor:
    """Map float ratings in {0.0, 0.5, ..., 5.0} to integer IDs in {0, 1, ..., 10}."""
    if ratings.is_floating_point():
        return torch.round(ratings * 2.0).to(torch.long).clamp_(0, NUM_RATINGS)
    return ratings.to(torch.long).clamp_(0, NUM_RATINGS)


class SlidingWindowTransformerBlock(nn.Module):
    """Pre-LN causal transformer encoder block using a supplied attention mask."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(embed_dim)
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.resid_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, allow_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=allow_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.resid_drop(self.proj(attn_out))
        x = x + self.ffn(self.norm2(x))
        return x


class RecoFoundationTransformerV1(nn.Module):
    """Transformer v1 for next-item recommendation with ratings, time gaps, and sliding window attention."""

    def __init__(
        self,
        num_items: int,
        embed_dim: int = DEFAULT_EMBED_DIM,
        max_len: int = DEFAULT_MAX_LEN,
        num_layers: int = DEFAULT_NUM_LAYERS,
        num_heads: int = DEFAULT_NUM_HEADS,
        window_size: int = DEFAULT_WINDOW_SIZE,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:
        super().__init__()
        if num_items < 1:
            raise ValueError(f"num_items must be positive, got {num_items}")
        if max_len < 1:
            raise ValueError(f"max_len must be positive, got {max_len}")
        if num_layers < 1:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        if window_size < 0:
            raise ValueError(f"window_size must be non-negative, got {window_size}")

        self.num_items = num_items
        self.embed_dim = embed_dim
        self.max_len = max_len
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.window_size = window_size
        self.dropout = dropout

        self.item_emb = nn.Embedding(num_items + 1, embed_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, embed_dim)
        self.rating_emb = nn.Embedding(NUM_RATINGS + 1, embed_dim, padding_idx=0)
        self.gap_emb = nn.Embedding(NUM_GAP_BUCKETS, embed_dim)
        self.emb_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [
                SlidingWindowTransformerBlock(embed_dim, num_heads, dropout)
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(embed_dim)

        # Band-shaped causal mask: position i attends to j iff 0 <= i - j <= window_size
        # (at most window_size positions immediately before i, plus i itself).
        idx = torch.arange(max_len, dtype=torch.long)
        dist = idx.unsqueeze(1) - idx.unsqueeze(0)
        window_causal_allow = (dist >= 0) & (dist <= window_size)
        self.register_buffer("window_causal_allow", window_causal_allow, persistent=False)
        self.register_buffer("positions", idx, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.item_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.rating_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.gap_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()
            self.rating_emb.weight[0].zero_()

        resid_std = 0.02 / math.sqrt(2.0 * self.num_layers)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        for block in self.blocks:
            nn.init.normal_(block.proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn[3].weight, mean=0.0, std=resid_std)

    def build_attention_mask(self, tokens: torch.Tensor) -> torch.Tensor:
        """Build boolean (B, 1, T, T) sliding-window causal + padding attention mask."""
        seq_len = tokens.shape[1]
        if seq_len > self.max_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_len {self.max_len}"
            )
        pad_mask = tokens == 0  # (B, T), True at padding positions
        band = self.window_causal_allow[:seq_len, :seq_len].unsqueeze(0)  # (1, T, T)
        key_is_pad = pad_mask.unsqueeze(1)  # (B, 1, T)
        query_is_non_pad = (~pad_mask).unsqueeze(2)  # (B, T, 1)
        blocked_pad_key = key_is_pad & query_is_non_pad
        # Padding queries attend causally to themselves so softmax never sees an all-False row.
        return (band & ~blocked_pad_key).unsqueeze(1)  # (B, 1, T, T)

    def encode(
        self,
        tokens: torch.Tensor,
        ratings: torch.Tensor,
        gap_buckets: torch.Tensor,
    ) -> torch.Tensor:
        """Encode left-padded sequences (B, T) -> hidden states (B, T, D)."""
        seq_len = tokens.shape[1]
        if seq_len > self.max_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_len {self.max_len}"
            )

        pad_mask = tokens == 0
        token_ids = tokens.long()
        rating_ids = ratings_to_ids(ratings)
        gap_ids = gap_buckets.long()
        pos_ids = self.positions[self.max_len - seq_len :]

        x = (
            self.item_emb(token_ids)
            + self.pos_emb(pos_ids).unsqueeze(0)
            + self.rating_emb(rating_ids)
            + self.gap_emb(gap_ids)
        )
        x = self.emb_drop(x)

        non_pad = (~pad_mask).unsqueeze(-1).to(x.dtype)
        x = x * non_pad

        allow_mask = self.build_attention_mask(tokens)
        for block in self.blocks:
            x = block(x, allow_mask)
            x = x * non_pad

        return self.final_norm(x)

    def score_all_items(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project hidden states onto all item embeddings via weight tying in float32."""
        return F.linear(hidden.float(), self.item_emb.weight.float())

    def forward(
        self,
        tokens: torch.Tensor,
        ratings: torch.Tensor,
        gap_buckets: torch.Tensor,
        *,
        return_all_logits: bool = True,
    ) -> torch.Tensor:
        """Encode inputs and optionally return full-catalog scores (B, T, num_items + 1)."""
        hidden = self.encode(tokens, ratings, gap_buckets)
        if return_all_logits:
            return self.score_all_items(hidden)
        return hidden

    def count_trainable_parameters(self) -> int:
        """Return total number of trainable parameters in this model."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def config_dict(self) -> dict[str, Any]:
        """Return constructor arguments needed to rebuild this model from a checkpoint."""
        return {
            "num_items": self.num_items,
            "embed_dim": self.embed_dim,
            "max_len": self.max_len,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "window_size": self.window_size,
            "dropout": self.dropout,
        }


def main() -> None:
    num_items = 59_047
    for n_layers in (6, 7):
        m = RecoFoundationTransformerV1(num_items=num_items, num_layers=n_layers)
        print(
            f"num_layers={n_layers}: trainable_params={m.count_trainable_parameters():,}"
        )

    m = RecoFoundationTransformerV1(num_items=num_items)
    mask = m.window_causal_allow
    assert bool(mask[200, 200]) is True
    assert bool(mask[200, 72]) is True
    assert bool(mask[200, 71]) is False
    assert bool(mask[200, 201]) is False
    assert int(mask[200].sum().item()) == 129
    print("Sliding window causal mask checks passed (window_size=128 -> 129 keys max).")


if __name__ == "__main__":
    main()
