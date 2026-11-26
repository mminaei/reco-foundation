"""Collect empirical evidence on RecBole 1.2.1 SASRec blockers at ML-25M scale.

Runs strictly safe, bounded probes (never allocating >30 GiB RAM):
  1. Direct Config check confirming RecBole 1.2.1 forbids repeatable=False on SASRec.
  2. Direct create_dataset() call with crosscheck/recbole/sasrec_ml25m.yaml on the
     real ml25m.{train,valid,test}.inter benchmark files to record the exact
     SequentialDataset._benchmark_presets() failure.
  3. Exact memory footprint calculation for SequentialDataset dense int64 tensors
     at MAX_ITEM_LIST_LENGTH=200 vs host RAM + swap.
  4. RTX 5080 GPU throughput microbenchmark of unmodified RecBole SASRec
     (hidden_size=64, 2 layers, 2 heads, dropout=0.2, seq_len=200, n_items=59,048)
     for loss_type='BPR' and loss_type='CE' to compute lower-bound epoch/run times.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import psutil
import pyarrow.parquet as pq
import torch

import recbole
from recbole.config import Config
from recbole.data import create_dataset
from recbole.data.interaction import Interaction
from recbole.model.sequential_recommender.sasrec import SASRec

SEQUENCES_PATH = Path("~/data/movielens/processed/sequences.parquet").expanduser()
SASREC_CONFIG = Path("crosscheck/recbole/sasrec_ml25m.yaml")
OUT_JSON = Path("crosscheck/recbole/logs/sasrec_blocker_evidence.json")
MAX_LEN = 200
N_ITEMS_INCL_PAD = 59_048


class _MinimalDatasetStub:
    """Minimal stub providing only fields SASRec.__init__ reads for GPU timing."""

    def __init__(self, n_items: int) -> None:
        self._n_items = n_items

    def num(self, field: str) -> int:
        return self._n_items


def bench_sasrec_gpu(loss_type: str, batch_size: int, steps: int = 50, warmup: int = 10) -> dict:
    """Measure unmodified RecBole SASRec GPU-only step throughput on RTX 5080."""
    cfg_dict = {
        "data_path": "crosscheck/recbole/dataset",
        "MAX_ITEM_LIST_LENGTH": MAX_LEN,
        "n_layers": 2,
        "n_heads": 2,
        "hidden_size": 64,
        "inner_size": 256,
        "hidden_dropout_prob": 0.2,
        "attn_dropout_prob": 0.2,
        "hidden_act": "gelu",
        "initializer_range": 0.02,
        "loss_type": loss_type,
        "repeatable": True,
        "use_gpu": True,
        "state": "ERROR",
    }
    if loss_type == "CE":
        cfg_dict["train_neg_sample_args"] = None
    else:
        cfg_dict["train_neg_sample_args"] = {
            "distribution": "uniform",
            "sample_num": 1,
            "alpha": 1.0,
            "dynamic": False,
        }

    config = Config(model="SASRec", dataset="ml25m", config_dict=cfg_dict)
    device = torch.device("cuda")
    model = SASRec(config, _MinimalDatasetStub(N_ITEMS_INCL_PAD)).to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Pre-allocate batch on GPU so this measures pure GPU compute (lower bound;
    # excludes CPU dataloader & Python negative-sampling overhead).
    seq = torch.randint(1, N_ITEMS_INCL_PAD, (batch_size, MAX_LEN), device=device, dtype=torch.long)
    seq_len = torch.full((batch_size,), MAX_LEN, device=device, dtype=torch.long)
    pos = torch.randint(1, N_ITEMS_INCL_PAD, (batch_size,), device=device, dtype=torch.long)
    inter_dict = {
        "item_id_list": seq,
        "item_length": seq_len,
        "item_id": pos,
    }
    if loss_type == "BPR":
        inter_dict["neg_item_id"] = torch.randint(
            1, N_ITEMS_INCL_PAD, (batch_size,), device=device, dtype=torch.long
        )
    inter = Interaction(inter_dict)

    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(warmup):
        opt.zero_grad(set_to_none=True)
        loss = model.calculate_loss(inter)
        loss.backward()
        opt.step()
    torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = model.calculate_loss(inter)
        loss.backward()
        opt.step()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    rows_per_sec = (batch_size * steps) / elapsed
    peak_vram_mib = torch.cuda.max_memory_allocated(device) / (1024**2)
    del model, opt, inter, seq, seq_len, pos
    torch.cuda.empty_cache()

    return {
        "loss_type": loss_type,
        "batch_size": batch_size,
        "steps": steps,
        "ms_per_step": round(1000.0 * elapsed / steps, 2),
        "rows_per_sec": round(rows_per_sec, 1),
        "peak_vram_mib": round(peak_vram_mib, 1),
        "est_sec_per_epoch_24_5M_rows_gpu_only": round(24_512_472 / rows_per_sec, 1),
        "est_hours_60_epochs_24_5M_rows_gpu_only": round((24_512_472 / rows_per_sec) * 60 / 3600, 2),
        "est_sec_per_epoch_15_1M_rows_gpu_only": round(15_116_474 / rows_per_sec, 1),
        "est_hours_60_epochs_15_1M_rows_gpu_only": round((15_116_474 / rows_per_sec) * 60 / 3600, 2),
    }


def main() -> None:
    vm = psutil.virtual_memory()
    sm = psutil.swap_memory()
    evidence: dict = {
        "recbole_version": recbole.__version__,
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "host_memory_gib": {
            "ram_total_gib": round(vm.total / (1024**3), 2),
            "ram_available_gib": round(vm.available / (1024**3), 2),
            "swap_total_gib": round(sm.total / (1024**3), 2),
            "total_virtual_mem_gib": round((vm.total + sm.total) / (1024**3), 2),
        },
    }

    # 1. repeatable=False check
    try:
        Config(
            model="SASRec",
            dataset="ml25m",
            config_dict={"repeatable": False, "loss_type": "BPR", "state": "ERROR"},
        )
        evidence["repeatable_false_check"] = {"status": "unexpected_success"}
    except Exception as exc:
        evidence["repeatable_false_check"] = {
            "status": "rejected_by_recbole",
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
        }

    # 2. Direct full-scale ml25m 3-column benchmark_filename check on SASRec
    t0 = time.perf_counter()
    try:
        cfg = Config(config_file_list=[str(SASREC_CONFIG)])
        _ = create_dataset(cfg)
        evidence["full_ml25m_3col_benchmark_check"] = {"status": "unexpected_success"}
    except Exception as exc:
        evidence["full_ml25m_3col_benchmark_check"] = {
            "status": "failed_in_sequential_dataset",
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
        }

    # 3. Exact tensor memory calculations from sequences.parquet
    table = pq.read_table(SEQUENCES_PATH, columns=["train_tokens"])
    tl = table["train_tokens"].combine_chunks()
    lens = np.diff(tl.offsets.to_numpy(zero_copy_only=False))
    total_train_tokens = int(lens.sum())
    n_users = int(len(lens))
    train_prefixes_all = int(np.maximum(lens - 1, 0).sum())
    total_prefixes_single_file = train_prefixes_all + 2 * n_users
    train_prefixes_last200 = int(np.minimum(np.maximum(lens - 1, 0), MAX_LEN).sum())
    total_rows_last200 = train_prefixes_last200 + 2 * n_users

    gib = 1024**3
    evidence["memory_math_max_len_200"] = {
        "n_users": n_users,
        "total_train_tokens": total_train_tokens,
        "single_file_data_aug_rows": total_prefixes_single_file,
        "single_file_item_id_list_int64_gib": round(
            total_prefixes_single_file * MAX_LEN * 8 / gib, 2
        ),
        "single_file_timestamp_list_float32_gib": round(
            total_prefixes_single_file * MAX_LEN * 4 / gib, 2
        ),
        "single_file_two_tensors_only_gib": round(
            total_prefixes_single_file * MAX_LEN * 12 / gib, 2
        ),
        "preaug_all_train_prefixes_rows": train_prefixes_all,
        "preaug_all_item_id_list_int64_gib": round(
            total_prefixes_single_file * MAX_LEN * 8 / gib, 2
        ),
        "preaug_last200_train_prefixes_rows": train_prefixes_last200,
        "preaug_last200_total_rows_with_val_test": total_rows_last200,
        "preaug_last200_item_id_list_int64_gib": round(
            total_rows_last200 * MAX_LEN * 8 / gib, 2
        ),
    }

    # 4. GPU-only throughput lower-bound microbenchmarks
    benches = []
    for loss_type, bsz in (("BPR", 2048), ("BPR", 128), ("CE", 2048), ("CE", 512)):
        try:
            benches.append(bench_sasrec_gpu(loss_type, bsz))
        except Exception as exc:
            benches.append(
                {
                    "loss_type": loss_type,
                    "batch_size": bsz,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    evidence["gpu_throughput_lower_bound"] = benches

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
