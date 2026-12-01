"""Metaflow example running the Project 1 (Protocol A) baseline pipeline end to end.

Runs locally from the repository root:

    python examples/metaflow/reco_flow.py run

Step graph:
    start -> prepare -> eval_poor_mans (foreach decays=[1.0, 0.9]) -> join
          -> train_bpr -> report -> end

This flow calls the repository's unmodified Protocol A scripts and frozen evaluator:
- src/tokenize.py (only if processed parquet files are missing)
- src/poor_mans.py + src/metrics.py (Poor Man's Inversion, decays 1.0 and 0.9)
- src/train_mf.py (BPR-MF, Part 2 configuration, writing embeddings to a temporary
  path so the frozen Part 2 mf_item_embeddings.npy artifact is never overwritten)
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from metaflow import FlowSpec, Parameter, current, step

REPO_ROOT = Path(__file__).resolve().parents[2]
HASH_CHUNK_BYTES = 1024 * 1024
RUNTIME_WARN_SECONDS = 30 * 60
DEFAULT_DECAYS: tuple[float, ...] = (1.0, 0.9)
EVAL_CUTOFF_K = 10

# Frozen Part 2 reference metrics from results/baselines.md (Protocol A, ML-25M).
PART2_REFERENCE: dict[str, dict[str, dict[str, float]]] = {
    "poor_mans_1.0": {
        "val": {"hr@10": 0.050117, "ndcg@10": 0.025079, "mrr@10": 0.017558},
        "test": {"hr@10": 0.048886, "ndcg@10": 0.024121, "mrr@10": 0.016708},
    },
    "poor_mans_0.9": {
        "val": {"hr@10": 0.069312, "ndcg@10": 0.035580, "mrr@10": 0.025429},
        "test": {"hr@10": 0.065220, "ndcg@10": 0.033653, "mrr@10": 0.024148},
    },
    "bpr_mf": {
        "val": {"hr@10": 0.085412, "ndcg@10": 0.042223, "mrr@10": 0.029295},
        "test": {"hr@10": 0.081346, "ndcg@10": 0.040741, "mrr@10": 0.028577},
    },
}

_VAL_RE = re.compile(
    r"^Validation:\s+HR@10=([0-9.]+),\s+NDCG@10=([0-9.]+),\s+MRR@10=([0-9.]+)$",
    re.MULTILINE,
)
_TEST_RE = re.compile(
    r"^Test:\s+HR@10=([0-9.]+),\s+NDCG@10=([0-9.]+),\s+MRR@10=([0-9.]+)$",
    re.MULTILINE,
)
_BEST_EPOCH_RE = re.compile(r"best_epoch=(\d+)")
_EARLY_STOP_RE = re.compile(r"^Early stopping at epoch (\d+)\b", re.MULTILINE)
_EPOCH_RE = re.compile(r"^Epoch\s+(\d+)/(\d+)\b", re.MULTILINE)
_RUNTIME_RE = re.compile(r"^Runtime:\s+([0-9.]+)s$", re.MULTILINE)


def _sha256_file(path: Path) -> str:
    """Compute a file's hex SHA-256 digest in fixed-size streaming chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _run_streaming_command(cmd: list[str], cwd: Path) -> str:
    """Run a child command, streaming combined output live and returning full text."""
    lines: list[str] = []
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    return_code = proc.wait()
    output = "".join(lines)
    if return_code != 0:
        raise RuntimeError(
            f"Command exited with status {return_code}: {' '.join(cmd)}"
        )
    return output


def _parse_bpr_output(output: str, max_epochs: int) -> dict[str, Any]:
    """Parse metrics and training metadata from unmodified src/train_mf.py stdout."""
    val_match = _VAL_RE.search(output)
    test_match = _TEST_RE.search(output)
    best_epoch_match = _BEST_EPOCH_RE.search(output)
    runtime_match = _RUNTIME_RE.search(output)

    if not (val_match and test_match and best_epoch_match and runtime_match):
        raise ValueError(
            "Failed to parse expected summary lines from src/train_mf.py output."
        )

    early_stop_match = _EARLY_STOP_RE.search(output)
    if early_stop_match:
        stopped_epoch = int(early_stop_match.group(1))
    else:
        epoch_matches = _EPOCH_RE.findall(output)
        stopped_epoch = int(epoch_matches[-1][0]) if epoch_matches else max_epochs

    return {
        "val_metrics": {
            "hr@10": float(val_match.group(1)),
            "ndcg@10": float(val_match.group(2)),
            "mrr@10": float(val_match.group(3)),
        },
        "test_metrics": {
            "hr@10": float(test_match.group(1)),
            "ndcg@10": float(test_match.group(2)),
            "mrr@10": float(test_match.group(3)),
        },
        "best_epoch": int(best_epoch_match.group(1)),
        "stopped_epoch": stopped_epoch,
        "script_runtime_s": float(runtime_match.group(1)),
    }


def _format_comparison_table(rows: list[dict[str, Any]]) -> str:
    """Format the Protocol A comparison table as Markdown."""
    header = (
        "| Model | Val HR@10 | Val NDCG@10 | Val MRR@10 | "
        "Test HR@10 | Test NDCG@10 | Test MRR@10 | "
        "Part 2 Test NDCG@10 | Delta Test NDCG@10 | Runtime |"
    )
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    lines = [header, sep]
    for row in rows:
        lines.append(
            f"| {row['model']} | "
            f"{row['val_hr10']:.6f} | {row['val_ndcg10']:.6f} | {row['val_mrr10']:.6f} | "
            f"{row['test_hr10']:.6f} | {row['test_ndcg10']:.6f} | {row['test_mrr10']:.6f} | "
            f"{row['ref_test_ndcg10']:.6f} | {row['delta_test_ndcg10']:+.6f} | "
            f"{row['runtime_s']:.1f}s |"
        )
    return "\n".join(lines)


class RecoFlow(FlowSpec):
    """Project 1 baseline pipeline (Protocol A) orchestrated with Metaflow."""

    seed = Parameter(
        "seed",
        default=42,
        type=int,
        help="Random seed for BPR-MF training (Part 2 default: 42).",
    )
    embed_dim = Parameter(
        "embed_dim",
        default=64,
        type=int,
        help="BPR-MF embedding dimension (Part 2 default: 64).",
    )
    lr = Parameter(
        "lr",
        default=0.001,
        type=float,
        help="BPR-MF Adam learning rate (Part 2 default: 0.001).",
    )
    batch_size = Parameter(
        "batch_size",
        default=8192,
        type=int,
        help="BPR-MF training batch size (Part 2 default: 8192).",
    )
    eval_batch_size = Parameter(
        "eval_batch_size",
        default=512,
        type=int,
        help="Full-catalog evaluation batch size (Part 2 default: 512).",
    )
    max_epochs = Parameter(
        "max_epochs",
        default=100,
        type=int,
        help="Maximum BPR-MF training epochs (Part 2 default: 100).",
    )
    patience = Parameter(
        "patience",
        default=10,
        type=int,
        help="Early-stopping patience on validation NDCG@10 (Part 2 default: 10).",
    )
    data_dir = Parameter(
        "data_dir",
        default="~/data/movielens/processed",
        type=str,
        help="Directory holding Protocol A sequences.parquet and items.parquet.",
    )
    raw_data_dir = Parameter(
        "raw_data_dir",
        default="~/data/movielens/ml-25m",
        type=str,
        help="Raw MovieLens 25M directory used only if processed parquet files are missing.",
    )

    @step
    def start(self) -> None:
        """Record Protocol A parameters and BPR-MF configuration as Metaflow artifacts."""
        self.flow_start_epoch = time.time()
        self.protocol = (
            "Protocol A (MovieLens 25M, chronological leave-last-2-out, "
            "full 59,047-item catalog, history masked)"
        )
        self.decays = list(DEFAULT_DECAYS)
        self.mf_config = {
            "embed_dim": int(self.embed_dim),
            "lr": float(self.lr),
            "batch_size": int(self.batch_size),
            "eval_batch_size": int(self.eval_batch_size),
            "max_epochs": int(self.max_epochs),
            "patience": int(self.patience),
            "seed": int(self.seed),
        }
        self.run_params = {
            "protocol": self.protocol,
            "seed": int(self.seed),
            "poor_mans_decays": list(self.decays),
            "mf_config": dict(self.mf_config),
            "data_dir": str(self.data_dir),
            "raw_data_dir": str(self.raw_data_dir),
        }
        print(
            f"Starting {current.flow_name}/{current.run_id} with seed={self.seed}, "
            f"MF config={self.mf_config}",
            flush=True,
        )
        self.next(self.prepare)

    @step
    def prepare(self) -> None:
        """Verify processed Protocol A parquet files, regenerate if absent, and hash."""
        import pyarrow.parquet as pq

        data_path = Path(self.data_dir).expanduser()
        raw_path = Path(self.raw_data_dir).expanduser()
        sequences_path = data_path / "sequences.parquet"
        items_path = data_path / "items.parquet"
        mf_emb_path = data_path / "mf_item_embeddings.npy"

        if not (sequences_path.is_file() and items_path.is_file()):
            missing = [
                p.name for p in (sequences_path, items_path) if not p.is_file()
            ]
            print(
                f"Missing processed file(s) {missing} in {self.data_dir}; "
                "regenerating via src/tokenize.py ...",
                flush=True,
            )
            for raw_file in (raw_path / "ratings.csv", raw_path / "movies.csv"):
                if not raw_file.is_file():
                    raise FileNotFoundError(
                        f"Cannot regenerate processed data; missing raw input {raw_file}"
                    )
            tokenize_cmd = [
                sys.executable,
                str(REPO_ROOT / "src" / "tokenize.py"),
                "--input-dir",
                str(raw_path),
                "--output-dir",
                str(data_path),
                "--seed",
                str(self.seed),
            ]
            _run_streaming_command(tokenize_cmd, cwd=REPO_ROOT)
            self.data_regenerated = True
        else:
            self.data_regenerated = False

        for required in (sequences_path, items_path):
            if not required.is_file():
                raise FileNotFoundError(
                    f"Required processed dataset file missing after prepare: {required}"
                )

        seq_meta = pq.read_metadata(sequences_path)
        items_meta = pq.read_metadata(items_path)
        if seq_meta.num_rows <= 0 or items_meta.num_rows <= 0:
            raise ValueError(
                f"Invalid empty parquet dataset: sequences={seq_meta.num_rows}, "
                f"items={items_meta.num_rows}"
            )

        if not mf_emb_path.is_file():
            raise FileNotFoundError(
                f"Poor Man's Inversion requires {mf_emb_path}. "
                "Run src/train_mf.py first to produce the reference MF item embeddings."
            )

        self.sequences_sha256 = _sha256_file(sequences_path)
        self.items_sha256 = _sha256_file(items_path)
        self.mf_embeddings_sha256 = _sha256_file(mf_emb_path)
        self.num_users = int(seq_meta.num_rows)
        self.num_items = int(items_meta.num_rows)
        self.data_fingerprints = {
            "sequences.parquet": {
                "sha256": self.sequences_sha256,
                "size_bytes": int(sequences_path.stat().st_size),
                "num_rows": self.num_users,
            },
            "items.parquet": {
                "sha256": self.items_sha256,
                "size_bytes": int(items_path.stat().st_size),
                "num_rows": self.num_items,
            },
            "mf_item_embeddings.npy": {
                "sha256": self.mf_embeddings_sha256,
                "size_bytes": int(mf_emb_path.stat().st_size),
            },
        }

        print(
            f"Verified Protocol A data ({self.num_users:,} users, "
            f"{self.num_items:,} items, regenerated={self.data_regenerated}):",
            flush=True,
        )
        print(f"  sequences.parquet      SHA-256: {self.sequences_sha256}", flush=True)
        print(f"  items.parquet          SHA-256: {self.items_sha256}", flush=True)
        print(f"  mf_item_embeddings.npy SHA-256: {self.mf_embeddings_sha256}", flush=True)

        self.next(self.eval_poor_mans, foreach="decays")

    @step
    def eval_poor_mans(self) -> None:
        """Evaluate Baseline 0 (Poor Man's Inversion) for one decay value."""
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))

        import numpy as np
        import torch

        from src.metrics import evaluate_ranking
        from src.poor_mans import compute_batch_user_vectors, load_data

        decay = float(self.input)
        data_path = Path(self.data_dir).expanduser()
        mf_emb_path = data_path / "mf_item_embeddings.npy"
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        item_emb_np = np.load(mf_emb_path).astype(np.float32, copy=False)
        item_emb = torch.from_numpy(item_emb_np).to(device)
        train_offsets, train_tokens, val_tokens, test_tokens = load_data(data_path)

        t0 = time.perf_counter()

        @torch.no_grad()
        def val_score_fn(start: int, end: int) -> torch.Tensor:
            user_vecs = compute_batch_user_vectors(
                start,
                end,
                train_offsets,
                train_tokens,
                item_emb,
                decay,
                extra_tokens=None,
            )
            return user_vecs @ item_emb.T

        @torch.no_grad()
        def test_score_fn(start: int, end: int) -> torch.Tensor:
            user_vecs = compute_batch_user_vectors(
                start,
                end,
                train_offsets,
                train_tokens,
                item_emb,
                decay,
                extra_tokens=val_tokens,
            )
            return user_vecs @ item_emb.T

        val_metrics = evaluate_ranking(
            val_score_fn,
            val_tokens,
            train_offsets,
            train_tokens,
            batch_size=int(self.eval_batch_size),
            k=EVAL_CUTOFF_K,
        )
        test_metrics = evaluate_ranking(
            test_score_fn,
            test_tokens,
            train_offsets,
            train_tokens,
            extra_history_tokens=val_tokens,
            batch_size=int(self.eval_batch_size),
            k=EVAL_CUTOFF_K,
        )
        runtime_s = time.perf_counter() - t0

        self.decay = decay
        self.variant = "plain average" if decay == 1.0 else "recency weighted"
        self.val_metrics = {k: float(v) for k, v in val_metrics.items()}
        self.test_metrics = {k: float(v) for k, v in test_metrics.items()}
        self.eval_runtime_s = float(runtime_s)
        self.eval_device = str(device)

        print(
            f"Poor Man's Inversion (decay={decay}, {self.variant}, device={device}) | "
            f"Val NDCG@10={self.val_metrics['ndcg@10']:.6f} | "
            f"Test NDCG@10={self.test_metrics['ndcg@10']:.6f} | {runtime_s:.1f}s",
            flush=True,
        )
        self.next(self.join)

    @step
    def join(self, inputs: Any) -> None:
        """Join the Poor Man's Inversion foreach branches and preserve shared artifacts."""
        self.poor_mans_results = {
            float(branch.decay): {
                "decay": float(branch.decay),
                "variant": str(branch.variant),
                "val_metrics": dict(branch.val_metrics),
                "test_metrics": dict(branch.test_metrics),
                "runtime_s": float(branch.eval_runtime_s),
                "device": str(branch.eval_device),
            }
            for branch in inputs
        }
        self.merge_artifacts(
            inputs,
            exclude=[
                "decay",
                "variant",
                "val_metrics",
                "test_metrics",
                "eval_runtime_s",
                "eval_device",
            ],
        )
        print(
            f"Joined {len(self.poor_mans_results)} Poor Man's Inversion branches: "
            f"decays={sorted(self.poor_mans_results.keys(), reverse=True)}",
            flush=True,
        )
        self.next(self.train_bpr)

    @step
    def train_bpr(self) -> None:
        """Train and evaluate Baseline 1 (BPR-MF) by invoking unmodified src/train_mf.py."""
        import numpy as np

        data_path = Path(self.data_dir).expanduser()
        t0 = time.perf_counter()

        # Write newly trained embeddings to a temporary file so the frozen Part 2
        # ~/data/movielens/processed/mf_item_embeddings.npy file is never overwritten.
        with tempfile.TemporaryDirectory(prefix="reco_flow_bpr_") as tmp_dir:
            emb_out = Path(tmp_dir) / "mf_item_embeddings.npy"
            train_cmd = [
                sys.executable,
                str(REPO_ROOT / "src" / "train_mf.py"),
                "--data-dir",
                str(data_path),
                "--save-embeddings",
                str(emb_out),
                "--embed-dim",
                str(self.embed_dim),
                "--lr",
                str(self.lr),
                "--batch-size",
                str(self.batch_size),
                "--eval-batch-size",
                str(self.eval_batch_size),
                "--max-epochs",
                str(self.max_epochs),
                "--patience",
                str(self.patience),
                "--seed",
                str(self.seed),
            ]
            output = _run_streaming_command(train_cmd, cwd=REPO_ROOT)

            if not emb_out.is_file():
                raise FileNotFoundError(
                    f"src/train_mf.py completed without writing {emb_out}"
                )
            self.bpr_embeddings_sha256 = _sha256_file(emb_out)
            self.bpr_embeddings_shape = tuple(
                int(dim) for dim in np.load(emb_out, mmap_mode="r").shape
            )

        parsed = _parse_bpr_output(output, max_epochs=int(self.max_epochs))
        step_runtime_s = time.perf_counter() - t0

        self.bpr_val_metrics = parsed["val_metrics"]
        self.bpr_test_metrics = parsed["test_metrics"]
        self.bpr_best_epoch = parsed["best_epoch"]
        self.bpr_stopped_epoch = parsed["stopped_epoch"]
        self.bpr_script_runtime_s = parsed["script_runtime_s"]
        self.bpr_step_runtime_s = float(step_runtime_s)

        ref_ndcg = PART2_REFERENCE["bpr_mf"]["test"]["ndcg@10"]
        delta_ndcg = self.bpr_test_metrics["ndcg@10"] - ref_ndcg
        print(
            f"BPR-MF finished (best_epoch={self.bpr_best_epoch}, "
            f"stopped_epoch={self.bpr_stopped_epoch}) | "
            f"Test NDCG@10={self.bpr_test_metrics['ndcg@10']:.6f} "
            f"(Part 2 ref={ref_ndcg:.6f}, delta={delta_ndcg:+.6f}) | "
            f"{step_runtime_s:.1f}s",
            flush=True,
        )
        self.next(self.report)

    @step
    def report(self) -> None:
        """Assemble the comparison table artifact and print the full run summary."""
        self.run_id = str(current.run_id)
        self.run_path = f"{current.flow_name}/{current.run_id}"
        self.total_runtime_s = float(time.time() - self.flow_start_epoch)

        rows: list[dict[str, Any]] = []
        for decay, ref_key, label in (
            (1.0, "poor_mans_1.0", "Poor Man's Inversion (decay=1.0)"),
            (0.9, "poor_mans_0.9", "Poor Man's Inversion (decay=0.9)"),
        ):
            res = self.poor_mans_results[decay]
            ref_val = PART2_REFERENCE[ref_key]["val"]
            ref_test = PART2_REFERENCE[ref_key]["test"]
            rows.append(
                {
                    "model": label,
                    "val_hr10": res["val_metrics"]["hr@10"],
                    "val_ndcg10": res["val_metrics"]["ndcg@10"],
                    "val_mrr10": res["val_metrics"]["mrr@10"],
                    "test_hr10": res["test_metrics"]["hr@10"],
                    "test_ndcg10": res["test_metrics"]["ndcg@10"],
                    "test_mrr10": res["test_metrics"]["mrr@10"],
                    "ref_val_ndcg10": ref_val["ndcg@10"],
                    "ref_test_ndcg10": ref_test["ndcg@10"],
                    "delta_val_ndcg10": res["val_metrics"]["ndcg@10"] - ref_val["ndcg@10"],
                    "delta_test_ndcg10": res["test_metrics"]["ndcg@10"] - ref_test["ndcg@10"],
                    "runtime_s": res["runtime_s"],
                }
            )

        bpr_ref_val = PART2_REFERENCE["bpr_mf"]["val"]
        bpr_ref_test = PART2_REFERENCE["bpr_mf"]["test"]
        bpr_delta_test_ndcg = self.bpr_test_metrics["ndcg@10"] - bpr_ref_test["ndcg@10"]
        rows.append(
            {
                "model": f"BPR-MF (dim={self.embed_dim}, seed={self.seed})",
                "val_hr10": self.bpr_val_metrics["hr@10"],
                "val_ndcg10": self.bpr_val_metrics["ndcg@10"],
                "val_mrr10": self.bpr_val_metrics["mrr@10"],
                "test_hr10": self.bpr_test_metrics["hr@10"],
                "test_ndcg10": self.bpr_test_metrics["ndcg@10"],
                "test_mrr10": self.bpr_test_metrics["mrr@10"],
                "ref_val_ndcg10": bpr_ref_val["ndcg@10"],
                "ref_test_ndcg10": bpr_ref_test["ndcg@10"],
                "delta_val_ndcg10": self.bpr_val_metrics["ndcg@10"] - bpr_ref_val["ndcg@10"],
                "delta_test_ndcg10": bpr_delta_test_ndcg,
                "runtime_s": self.bpr_script_runtime_s,
            }
        )

        self.comparison_table = rows
        self.bpr_delta_test_ndcg10 = float(bpr_delta_test_ndcg)
        self.runtime_exceeded_30m = self.total_runtime_s > RUNTIME_WARN_SECONDS

        table_md = _format_comparison_table(rows)
        report_lines = [
            f"=== RecoFlow Baseline Comparison ({self.run_path}) ===",
            f"Metaflow run id:          {self.run_id}",
            f"Metaflow run path:        {self.run_path}",
            f"Protocol:                 {self.protocol}",
            f"sequences.parquet SHA256: {self.sequences_sha256}",
            f"items.parquet SHA256:     {self.items_sha256}",
            f"BPR-MF best/stopped ep:   {self.bpr_best_epoch} / {self.bpr_stopped_epoch}",
            f"BPR-MF Test NDCG@10:      {self.bpr_test_metrics['ndcg@10']:.6f} "
            f"(Part 2 ref {bpr_ref_test['ndcg@10']:.6f}, delta {bpr_delta_test_ndcg:+.6f})",
            f"Total wall-clock time:    {self.total_runtime_s:.1f}s ({self.total_runtime_s / 60.0:.2f} min)",
        ]
        if self.runtime_exceeded_30m:
            report_lines.append(
                "Runtime note: total wall-clock runtime exceeded 30 minutes "
                "(full 100-epoch / patience-10 BPR-MF budget preserved)."
            )
        report_lines.extend(["", table_md, ""])

        self.report_text = "\n".join(report_lines)
        print(self.report_text, flush=True)
        self.next(self.end)

    @step
    def end(self) -> None:
        """Complete the RecoFlow run."""
        print(f"RecoFlow finished: {self.run_path}", flush=True)


if __name__ == "__main__":
    RecoFlow()
