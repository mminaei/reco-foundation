"""RecoFoundation Transformer v1 with multi-signal events and configurable causal attention."""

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
NUM_GENRES = 20  # Genre IDs 0..19 from src/genre_map.json.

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
    """Transformer v1 for next-item recommendation with ratings, time gaps, and configurable causal attention."""

    def __init__(
        self,
        num_items: int,
        embed_dim: int = DEFAULT_EMBED_DIM,
        max_len: int = DEFAULT_MAX_LEN,
        num_layers: int = DEFAULT_NUM_LAYERS,
        num_heads: int = DEFAULT_NUM_HEADS,
        window_size: int = DEFAULT_WINDOW_SIZE,
        dropout: float = DEFAULT_DROPOUT,
        use_genre_profile: bool = False,
        num_genres: int = NUM_GENRES,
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
        if use_genre_profile and num_genres < 1:
            raise ValueError(f"num_genres must be positive, got {num_genres}")

        self.num_items = num_items
        self.embed_dim = embed_dim
        self.max_len = max_len
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.window_size = window_size
        self.dropout = dropout
        self.use_genre_profile = bool(use_genre_profile)
        self.num_genres = int(num_genres)

        self.item_emb = nn.Embedding(num_items + 1, embed_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, embed_dim)
        self.rating_emb = nn.Embedding(NUM_RATINGS + 1, embed_dim, padding_idx=0)
        self.gap_emb = nn.Embedding(NUM_GAP_BUCKETS, embed_dim)
        self.profile_proj: nn.Linear | None = (
            nn.Linear(self.num_genres, embed_dim, bias=False)
            if self.use_genre_profile
            else None
        )
        self.emb_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [
                SlidingWindowTransformerBlock(embed_dim, num_heads, dropout)
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(embed_dim)

        # Causal attention mask: position i attends to j iff 0 <= i - j, and
        # i - j <= window_size only when window_size > 0. window_size == 0 selects
        # full causal attention (no sliding window restriction).
        idx = torch.arange(max_len, dtype=torch.long)
        dist = idx.unsqueeze(1) - idx.unsqueeze(0)
        if window_size > 0:
            window_causal_allow = (dist >= 0) & (dist <= window_size)
        else:
            window_causal_allow = dist >= 0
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
        """Build boolean (B, 1, T, T) causal (+ optional sliding-window) and padding attention mask."""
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
        genre_profiles: torch.Tensor | None = None,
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
        if self.profile_proj is not None:
            if genre_profiles is None:
                raise ValueError(
                    "genre_profiles must be provided when use_genre_profile=True"
                )
            expected_shape = (tokens.shape[0], seq_len, self.num_genres)
            if tuple(genre_profiles.shape) != expected_shape:
                raise ValueError(
                    f"Expected genre_profiles shape {expected_shape}, "
                    f"got {tuple(genre_profiles.shape)}"
                )
            x = x + self.profile_proj(
                genre_profiles.to(dtype=self.profile_proj.weight.dtype)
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
        genre_profiles: torch.Tensor | None = None,
        *,
        return_all_logits: bool = True,
    ) -> torch.Tensor:
        """Encode inputs and optionally return full-catalog scores (B, T, num_items + 1)."""
        hidden = self.encode(
            tokens, ratings, gap_buckets, genre_profiles=genre_profiles
        )
        if return_all_logits:
            return self.score_all_items(hidden)
        return hidden

    def count_trainable_parameters(self) -> int:
        """Return total number of trainable parameters in this model."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def config_dict(self) -> dict[str, Any]:
        """Return constructor arguments needed to rebuild this model from a checkpoint."""
        cfg: dict[str, Any] = {
            "num_items": self.num_items,
            "embed_dim": self.embed_dim,
            "max_len": self.max_len,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "window_size": self.window_size,
            "dropout": self.dropout,
        }
        if self.use_genre_profile:
            cfg["use_genre_profile"] = True
            cfg["num_genres"] = self.num_genres
        return cfg


@torch.no_grad()
def run_attention_unit_checks() -> dict[str, float]:
    """Run tiny-scale unit checks for full attention, sliding window=128, and padding isolation."""
    results: dict[str, float] = {}

    # (a) window=0: perturbing token at position 0 changes output at position 499,
    # while causal isolation still holds (perturbing position 200 does not change 0..199).
    torch.manual_seed(0)
    m_full = RecoFoundationTransformerV1(
        num_items=64,
        embed_dim=32,
        max_len=500,
        num_layers=1,
        num_heads=4,
        window_size=0,
        dropout=0.0,
    )
    m_full.eval()
    tokens = torch.randint(1, 65, (1, 500), dtype=torch.long)
    ratings = torch.full((1, 500), 4.0, dtype=torch.float32)
    gaps = torch.randint(0, NUM_GAP_BUCKETS, (1, 500), dtype=torch.long)

    out_base = m_full.encode(tokens, ratings, gaps)
    tokens_p0 = tokens.clone()
    tokens_p0[0, 0] = (tokens_p0[0, 0] % 64) + 1
    out_p0 = m_full.encode(tokens_p0, ratings, gaps)
    diff_pos499 = float((out_p0[0, 499] - out_base[0, 499]).abs().max().item())
    if diff_pos499 <= 0.0:
        raise AssertionError(
            f"window=0 check failed: perturbing pos 0 did not change pos 499 (diff={diff_pos499})"
        )
    results["window0_pos0_to_pos499_diff"] = diff_pos499

    tokens_p200 = tokens.clone()
    tokens_p200[0, 200] = (tokens_p200[0, 200] % 64) + 1
    out_p200_full = m_full.encode(tokens_p200, ratings, gaps)
    causal_leak_full = float((out_p200_full[0, :200] - out_base[0, :200]).abs().max().item())
    if causal_leak_full != 0.0:
        raise AssertionError(
            f"window=0 causal check failed: max diff at pos 0..199 is {causal_leak_full}"
        )
    results["window0_causal_leak"] = causal_leak_full

    # (b) window=128: perturbing position 200 changes position 328 and not positions 329..499.
    torch.manual_seed(0)
    m_win = RecoFoundationTransformerV1(
        num_items=64,
        embed_dim=32,
        max_len=500,
        num_layers=1,
        num_heads=4,
        window_size=128,
        dropout=0.0,
    )
    m_win.eval()
    out_win_base = m_win.encode(tokens, ratings, gaps)
    out_win_p200 = m_win.encode(tokens_p200, ratings, gaps)
    diff_pos328 = float((out_win_p200[0, 328] - out_win_base[0, 328]).abs().max().item())
    diff_pos329_499 = float(
        (out_win_p200[0, 329:] - out_win_base[0, 329:]).abs().max().item()
    )
    if diff_pos328 <= 0.0:
        raise AssertionError(
            f"window=128 check failed: perturbing pos 200 did not change pos 328 (diff={diff_pos328})"
        )
    if diff_pos329_499 != 0.0:
        raise AssertionError(
            f"window=128 check failed: perturbing pos 200 changed pos 329..499 (max diff={diff_pos329_499})"
        )
    results["window128_pos200_to_pos328_diff"] = diff_pos328
    results["window128_pos200_to_pos329_499_diff"] = diff_pos329_499

    # (c) Padding isolation in both window=0 and window=128 (multi-layer check).
    pad_len = 220
    real_len = 500 - pad_len
    for win in (0, 128):
        torch.manual_seed(1)
        m_pad = RecoFoundationTransformerV1(
            num_items=64,
            embed_dim=32,
            max_len=500,
            num_layers=2,
            num_heads=4,
            window_size=win,
            dropout=0.0,
        )
        m_pad.eval()

        real_tokens = torch.randint(1, 65, (1, real_len), dtype=torch.long)
        real_ratings = torch.full((1, real_len), 3.5, dtype=torch.float32)
        real_gaps = torch.randint(0, NUM_GAP_BUCKETS, (1, real_len), dtype=torch.long)

        padded_tokens = torch.cat(
            [torch.zeros((1, pad_len), dtype=torch.long), real_tokens], dim=1
        )
        padded_ratings_a = torch.cat(
            [torch.zeros((1, pad_len), dtype=torch.float32), real_ratings], dim=1
        )
        padded_gaps_a = torch.cat(
            [torch.zeros((1, pad_len), dtype=torch.long), real_gaps], dim=1
        )
        padded_ratings_b = torch.cat(
            [torch.full((1, pad_len), 5.0, dtype=torch.float32), real_ratings], dim=1
        )
        padded_gaps_b = torch.cat(
            [torch.full((1, pad_len), 4, dtype=torch.long), real_gaps], dim=1
        )

        allow_mask = m_pad.build_attention_mask(padded_tokens)
        if bool(allow_mask[0, 0, pad_len:, :pad_len].any().item()):
            raise AssertionError(
                f"Padding isolation mask check failed for window={win}: "
                "non-padding query attends to padding key"
            )
        if not bool(allow_mask.any(dim=-1).all().item()):
            raise AssertionError(
                f"Padding mask has an all-False query row for window={win}"
            )

        out_a = m_pad.encode(padded_tokens, padded_ratings_a, padded_gaps_a)
        out_b = m_pad.encode(padded_tokens, padded_ratings_b, padded_gaps_b)
        out_unpadded = m_pad.encode(real_tokens, real_ratings, real_gaps)

        if not torch.isfinite(out_a).all() or not torch.isfinite(out_b).all():
            raise AssertionError(f"Non-finite outputs detected for window={win}")

        pad_perturb_diff = float(
            (out_a[0, pad_len:] - out_b[0, pad_len:]).abs().max().item()
        )
        unpadded_match_diff = float(
            (out_a[0, pad_len:] - out_unpadded[0]).abs().max().item()
        )
        if pad_perturb_diff != 0.0:
            raise AssertionError(
                f"Padding perturbation leaked into non-padding outputs for window={win}: "
                f"max diff={pad_perturb_diff}"
            )
        if unpadded_match_diff > 1e-5:
            raise AssertionError(
                f"Left-padded output diverged from unpadded sequence for window={win}: "
                f"max diff={unpadded_match_diff}"
            )
        results[f"pad_perturb_diff_w{win}"] = pad_perturb_diff
        results[f"pad_vs_unpadded_diff_w{win}"] = unpadded_match_diff

    return results


@torch.no_grad()
def run_genre_profile_unit_checks() -> dict[str, float]:
    """Run unit checks for genre profile projection, padding isolation, and causality."""
    results: dict[str, float] = {}

    pad_len = 220
    real_len = 500 - pad_len
    for win in (0, 128):
        torch.manual_seed(7)
        m = RecoFoundationTransformerV1(
            num_items=64,
            embed_dim=32,
            max_len=500,
            num_layers=2,
            num_heads=4,
            window_size=win,
            dropout=0.0,
            use_genre_profile=True,
            num_genres=NUM_GENRES,
        )
        m.eval()

        # Zero profile projects to exact zero because profile_proj has bias=False.
        assert m.profile_proj is not None
        zero_proj_max = float(
            m.profile_proj(torch.zeros((1, 1, NUM_GENRES), dtype=torch.float32))
            .abs()
            .max()
            .item()
        )
        if zero_proj_max != 0.0:
            raise AssertionError(
                f"profile_proj(0) is non-zero for window={win}: max={zero_proj_max}"
            )
        results[f"gp_zero_proj_w{win}"] = zero_proj_max

        real_tokens = torch.randint(1, 65, (1, real_len), dtype=torch.long)
        real_ratings = torch.full((1, real_len), 3.5, dtype=torch.float32)
        real_gaps = torch.randint(0, NUM_GAP_BUCKETS, (1, real_len), dtype=torch.long)
        raw_profiles = torch.rand((1, real_len, NUM_GENRES), dtype=torch.float32)
        real_profiles = raw_profiles / raw_profiles.sum(dim=-1, keepdim=True)

        padded_tokens = torch.cat(
            [torch.zeros((1, pad_len), dtype=torch.long), real_tokens], dim=1
        )
        padded_ratings_a = torch.cat(
            [torch.zeros((1, pad_len), dtype=torch.float32), real_ratings], dim=1
        )
        padded_gaps_a = torch.cat(
            [torch.zeros((1, pad_len), dtype=torch.long), real_gaps], dim=1
        )
        padded_profiles_a = torch.cat(
            [torch.zeros((1, pad_len, NUM_GENRES), dtype=torch.float32), real_profiles],
            dim=1,
        )

        # Perturb ratings, gap buckets, and genre profiles at all padded positions,
        # and also perturb the pad token embedding (item_emb.weight[0]).
        padded_ratings_b = torch.cat(
            [torch.full((1, pad_len), 5.0, dtype=torch.float32), real_ratings], dim=1
        )
        padded_gaps_b = torch.cat(
            [torch.full((1, pad_len), 4, dtype=torch.long), real_gaps], dim=1
        )
        rand_pad_prof = torch.rand((1, pad_len, NUM_GENRES), dtype=torch.float32)
        rand_pad_prof = rand_pad_prof / rand_pad_prof.sum(dim=-1, keepdim=True)
        padded_profiles_b = torch.cat([rand_pad_prof, real_profiles], dim=1)

        out_a = m.encode(
            padded_tokens, padded_ratings_a, padded_gaps_a, padded_profiles_a
        )
        out_b = m.encode(
            padded_tokens, padded_ratings_b, padded_gaps_b, padded_profiles_b
        )

        saved_pad_emb = m.item_emb.weight[0].clone()
        try:
            m.item_emb.weight[0].fill_(3.25)
            out_pad_tok_emb = m.encode(
                padded_tokens, padded_ratings_b, padded_gaps_b, padded_profiles_b
            )
        finally:
            m.item_emb.weight[0].copy_(saved_pad_emb)

        out_unpadded = m.encode(real_tokens, real_ratings, real_gaps, real_profiles)

        if not (
            torch.isfinite(out_a).all()
            and torch.isfinite(out_b).all()
            and torch.isfinite(out_pad_tok_emb).all()
        ):
            raise AssertionError(
                f"Non-finite outputs detected with genre_profile=True for window={win}"
            )

        pad_perturb_diff = float(
            (out_a[0, pad_len:] - out_b[0, pad_len:]).abs().max().item()
        )
        pad_tok_emb_diff = float(
            (out_a[0, pad_len:] - out_pad_tok_emb[0, pad_len:]).abs().max().item()
        )
        unpadded_diff = float(
            (out_a[0, pad_len:] - out_unpadded[0]).abs().max().item()
        )
        if pad_perturb_diff != 0.0:
            raise AssertionError(
                f"Genre-profile padding perturbation leaked for window={win}: {pad_perturb_diff}"
            )
        if pad_tok_emb_diff != 0.0:
            raise AssertionError(
                f"Pad token embedding perturbation leaked for window={win}: {pad_tok_emb_diff}"
            )
        if unpadded_diff > 1e-5:
            raise AssertionError(
                f"Left-padded output diverged from unpadded for window={win}: {unpadded_diff}"
            )

        # Verify perturbing a non-padding profile changes that/later positions, not earlier ones.
        probe_pos = pad_len + 20
        profiles_mod = padded_profiles_a.clone()
        profiles_mod[0, probe_pos] = torch.roll(profiles_mod[0, probe_pos], shifts=1)
        out_mod = m.encode(
            padded_tokens, padded_ratings_a, padded_gaps_a, profiles_mod
        )
        earlier_diff = float(
            (out_mod[0, pad_len:probe_pos] - out_a[0, pad_len:probe_pos])
            .abs()
            .max()
            .item()
        )
        at_probe_diff = float(
            (out_mod[0, probe_pos] - out_a[0, probe_pos]).abs().max().item()
        )
        if earlier_diff != 0.0:
            raise AssertionError(
                f"Genre-profile causal leak before pos {probe_pos} for window={win}: {earlier_diff}"
            )
        if at_probe_diff <= 0.0:
            raise AssertionError(
                f"Perturbing non-padding profile had zero effect for window={win}"
            )

        results[f"gp_pad_perturb_diff_w{win}"] = pad_perturb_diff
        results[f"gp_pad_tok_emb_diff_w{win}"] = pad_tok_emb_diff
        results[f"gp_pad_vs_unpadded_diff_w{win}"] = unpadded_diff
        results[f"gp_nonpad_effect_w{win}"] = at_probe_diff
        results[f"gp_causal_leak_w{win}"] = earlier_diff

    return results


def main() -> None:
    num_items = 59_047
    for win in (128, 0):
        m = RecoFoundationTransformerV1(num_items=num_items, window_size=win)
        params = m.count_trainable_parameters()
        assert params == 20_777_216, f"Expected 20,777,216 params, got {params:,}"
        print(f"window_size={win}, genre_profile=off: trainable_params={params:,}")

        m_gp = RecoFoundationTransformerV1(
            num_items=num_items, window_size=win, use_genre_profile=True
        )
        params_gp = m_gp.count_trainable_parameters()
        assert params_gp == 20_782_336, f"Expected 20,782,336 params, got {params_gp:,}"
        print(f"window_size={win}, genre_profile=on:  trainable_params={params_gp:,}")

    m_win = RecoFoundationTransformerV1(num_items=num_items, window_size=128)
    mask_win = m_win.window_causal_allow
    assert bool(mask_win[200, 200]) is True
    assert bool(mask_win[200, 72]) is True
    assert bool(mask_win[200, 71]) is False
    assert bool(mask_win[200, 201]) is False
    assert int(mask_win[200].sum().item()) == 129

    m_full = RecoFoundationTransformerV1(num_items=num_items, window_size=0)
    mask_full = m_full.window_causal_allow
    assert bool(mask_full[499, 0]) is True
    assert bool(mask_full[499, 499]) is True
    assert bool(mask_full[200, 201]) is False
    assert int(mask_full[499].sum().item()) == 500

    check_results = run_attention_unit_checks()
    for name, val in check_results.items():
        print(f"check {name}={val:.6e}")
    gp_results = run_genre_profile_unit_checks()
    for name, val in gp_results.items():
        print(f"check {name}={val:.6e}")
    print("All attention window, genre profile, and padding isolation unit checks passed.")


if __name__ == "__main__":
    main()
