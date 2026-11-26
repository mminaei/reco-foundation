"""Generate RecBole benchmark .inter files from sequences.parquet.

Produces three pre-split atomic interaction files under the output directory:
    <dataset>.train.inter  (all train_tokens interactions)
    <dataset>.valid.inter  (one validation_token interaction per user)
    <dataset>.test.inter   (one test_token interaction per user)

Because sequences.parquet stores exact chronological order (train_tokens ->
validation_token -> test_token) rather than raw Unix timestamps, strictly
increasing per-user ordinal timestamps (1..L for train, L+1 for valid, L+2 for
test) are emitted so any timestamp sort reproduces the exact parquet order with
zero tie-breaking ambiguity.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.parquet as pq

HEADER = "user_id:token\titem_id:token\ttimestamp:float\n"
CHUNK_USERS = 25_000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sequences-path",
        type=Path,
        default=Path("~/data/movielens/processed/sequences.parquet").expanduser(),
        help="Path to processed sequences.parquet.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("crosscheck/recbole/dataset/ml25m"),
        help="Directory where <dataset>.{train,valid,test}.inter will be written.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="ml25m",
        help="RecBole dataset prefix (filenames: <name>.{train,valid,test}.inter).",
    )
    parser.add_argument(
        "--verify-json",
        type=Path,
        default=Path("crosscheck/recbole/dataset/ml25m/split_verification.json"),
        help="Optional path to write verification summary JSON.",
    )
    args = parser.parse_args()
    args.sequences_path = args.sequences_path.expanduser()
    args.output_dir = args.output_dir.expanduser()
    if args.verify_json is not None:
        args.verify_json = args.verify_json.expanduser()
    return args


def write_inter_table(
    path: Path,
    user_ids: np.ndarray,
    item_ids: np.ndarray,
    timestamps: np.ndarray,
) -> None:
    """Write a single RecBole .inter TSV file cleanly with PyArrow."""
    write_opts = pa_csv.WriteOptions(
        include_header=False,
        delimiter="\t",
        quoting_style="none",
    )
    with open(path, "wb") as f:
        f.write(HEADER.encode("utf-8"))
        table = pa.table(
            {
                "user_id": pa.array(user_ids, type=pa.int32()),
                "item_id": pa.array(item_ids, type=pa.int32()),
                "timestamp": pa.array(timestamps, type=pa.int64()),
            }
        )
        pa_csv.write_csv(table, f, write_options=write_opts)


def write_train_inter_chunked(
    path: Path,
    user_ids: np.ndarray,
    train_offsets: np.ndarray,
    train_tokens: np.ndarray,
) -> int:
    """Write <dataset>.train.inter in user chunks to keep peak RAM low."""
    write_opts = pa_csv.WriteOptions(
        include_header=False,
        delimiter="\t",
        quoting_style="none",
    )
    num_users = len(user_ids)
    rows_written = 0
    with open(path, "wb") as f:
        f.write(HEADER.encode("utf-8"))
        for start_u in range(0, num_users, CHUNK_USERS):
            end_u = min(start_u + CHUNK_USERS, num_users)
            seg_start = int(train_offsets[start_u])
            seg_end = int(train_offsets[end_u])
            lengths = np.diff(train_offsets[start_u : end_u + 1])

            chunk_users = np.repeat(user_ids[start_u:end_u], lengths)
            chunk_items = train_tokens[seg_start:seg_end]

            # Per-user 1-based ordinal timestamps: 1, 2, ..., len(train_u)
            n_rows = seg_end - seg_start
            group_starts = np.repeat(
                train_offsets[start_u:end_u] - seg_start, lengths
            )
            chunk_ts = (np.arange(n_rows, dtype=np.int64) - group_starts) + 1

            table = pa.table(
                {
                    "user_id": pa.array(chunk_users, type=pa.int32()),
                    "item_id": pa.array(chunk_items, type=pa.int32()),
                    "timestamp": pa.array(chunk_ts, type=pa.int64()),
                }
            )
            pa_csv.write_csv(table, f, write_options=write_opts)
            rows_written += n_rows
    return rows_written


def verify_inter_file(path: Path) -> dict[str, int]:
    """Read back an .inter file via PyArrow CSV and summarize counts and ranges."""
    read_opts = pa_csv.ReadOptions(skip_rows=1, column_names=["user_id", "item_id", "timestamp"])
    parse_opts = pa_csv.ParseOptions(delimiter="\t")
    convert_opts = pa_csv.ConvertOptions(
        column_types={
            "user_id": pa.int32(),
            "item_id": pa.int32(),
            "timestamp": pa.int64(),
        }
    )
    table = pa_csv.read_csv(
        path,
        read_options=read_opts,
        parse_options=parse_opts,
        convert_options=convert_opts,
    )
    u = table["user_id"].to_numpy()
    i = table["item_id"].to_numpy()
    ts = table["timestamp"].to_numpy()
    return {
        "rows": int(table.num_rows),
        "unique_users": int(len(np.unique(u))),
        "unique_items": int(len(np.unique(i))),
        "min_user": int(u.min()),
        "max_user": int(u.max()),
        "min_item": int(i.min()),
        "max_item": int(i.max()),
        "min_timestamp": int(ts.min()),
        "max_timestamp": int(ts.max()),
    }


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    if not args.sequences_path.is_file():
        raise FileNotFoundError(f"Missing sequences parquet: {args.sequences_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    seq_table = pq.read_table(
        args.sequences_path,
        columns=["user_id", "train_tokens", "validation_token", "test_token"],
    )
    user_ids = np.array(
        seq_table["user_id"].to_numpy(zero_copy_only=False), dtype=np.int32, copy=True
    )
    train_list = seq_table["train_tokens"].combine_chunks()
    train_offsets = np.array(
        train_list.offsets.to_numpy(zero_copy_only=False), dtype=np.int64, copy=True
    )
    train_tokens = np.array(
        train_list.values.to_numpy(zero_copy_only=False), dtype=np.int32, copy=True
    )
    val_tokens = np.array(
        seq_table["validation_token"].to_numpy(zero_copy_only=False),
        dtype=np.int32,
        copy=True,
    )
    test_tokens = np.array(
        seq_table["test_token"].to_numpy(zero_copy_only=False),
        dtype=np.int32,
        copy=True,
    )

    train_lengths = np.diff(train_offsets)
    val_ts = train_lengths + 1
    test_ts = train_lengths + 2

    train_path = args.output_dir / f"{args.dataset_name}.train.inter"
    valid_path = args.output_dir / f"{args.dataset_name}.valid.inter"
    test_path = args.output_dir / f"{args.dataset_name}.test.inter"

    train_written = write_train_inter_chunked(
        train_path, user_ids, train_offsets, train_tokens
    )
    write_inter_table(valid_path, user_ids, val_tokens, val_ts)
    write_inter_table(test_path, user_ids, test_tokens, test_ts)

    # Read-back verification against parquet ground truth
    train_stats = verify_inter_file(train_path)
    valid_stats = verify_inter_file(valid_path)
    test_stats = verify_inter_file(test_path)

    all_items = np.unique(np.concatenate([train_tokens, val_tokens, test_tokens]))
    all_users = np.unique(user_ids)

    expected_train = int(len(train_tokens))
    expected_valid = int(len(val_tokens))
    expected_test = int(len(test_tokens))
    expected_total = expected_train + expected_valid + expected_test

    assert train_written == expected_train == train_stats["rows"], (
        f"Train row mismatch: {train_written} vs {expected_train} vs {train_stats['rows']}"
    )
    assert expected_valid == valid_stats["rows"], (
        f"Valid row mismatch: {expected_valid} vs {valid_stats['rows']}"
    )
    assert expected_test == test_stats["rows"], (
        f"Test row mismatch: {expected_test} vs {test_stats['rows']}"
    )
    assert len(all_users) == 162_541, f"Expected 162,541 users, got {len(all_users)}"
    assert len(all_items) == 59_047, f"Expected 59,047 items, got {len(all_items)}"
    assert int(all_items.min()) == 1 and int(all_items.max()) == 59_047, (
        f"Item token range mismatch: [{all_items.min()}, {all_items.max()}]"
    )
    assert train_stats["unique_users"] == 162_541
    assert valid_stats["unique_users"] == 162_541
    assert test_stats["unique_users"] == 162_541

    # Also verify exact union unique items from disk files
    read_opts = pa_csv.ReadOptions(skip_rows=1, column_names=["user_id", "item_id", "timestamp"])
    parse_opts = pa_csv.ParseOptions(delimiter="\t")
    convert_opts = pa_csv.ConvertOptions(
        include_columns=["item_id"],
        column_types={"item_id": pa.int32()},
    )
    disk_items = np.unique(
        np.concatenate(
            [
                pa_csv.read_csv(
                    p,
                    read_options=read_opts,
                    parse_options=parse_opts,
                    convert_options=convert_opts,
                )["item_id"].to_numpy()
                for p in (train_path, valid_path, test_path)
            ]
        )
    )
    assert len(disk_items) == 59_047 and int(disk_items.min()) == 1 and int(disk_items.max()) == 59_047

    elapsed = time.perf_counter() - t0
    summary = {
        "sequences_path": str(args.sequences_path),
        "output_dir": str(args.output_dir),
        "dataset_name": args.dataset_name,
        "timestamp_semantics": "per_user_ordinal_1_to_L_train_Lplus1_valid_Lplus2_test",
        "parquet_counts": {
            "users": int(len(all_users)),
            "items": int(len(all_items)),
            "train_interactions": expected_train,
            "valid_interactions": expected_valid,
            "test_interactions": expected_test,
            "total_interactions": expected_total,
        },
        "disk_files": {
            "train": train_stats,
            "valid": valid_stats,
            "test": test_stats,
            "union_unique_items": int(len(disk_items)),
            "union_total_interactions": int(
                train_stats["rows"] + valid_stats["rows"] + test_stats["rows"]
            ),
        },
        "elapsed_seconds": round(elapsed, 2),
    }

    if args.verify_json is not None:
        args.verify_json.parent.mkdir(parents=True, exist_ok=True)
        args.verify_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
