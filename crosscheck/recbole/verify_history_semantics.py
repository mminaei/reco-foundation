"""Verify RecBole's exact history semantics for SASRec and BPR on 3 sampled users.

Tests four concrete behaviors of unmodified RecBole 1.2.1 on 3 users drawn from
~/data/movielens/processed/sequences.parquet (spanning short <200 and long >200
histories):
  1. SASRec + 3-column benchmark_filename (.train/.valid/.test.inter):
     demonstrates whether SequentialDataset can consume 1-row-per-interaction
     benchmark files.
  2. SASRec + pre-augmented sequential benchmark_filename (item_id_list:token_seq):
     prints the exact test-time sequence SASRec consumes and checks whether
     FullSortEvalDataLoader masks history.
  3. SASRec + single .inter file with LS: valid_and_test, order: TO,
     MAX_ITEM_LIST_LENGTH: 200: prints the exact test-time sequence SASRec
     consumes and compares element-for-element against parquet
     (train_tokens + [validation_token])[-200:].
  4. BPR + 3-column benchmark_filename (.train/.valid/.test.inter):
     confirms FullSortEvalDataLoader masks train at valid time and
     train + validation at test time.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.utils import get_model, init_seed

SEQUENCES_PATH = Path("~/data/movielens/processed/sequences.parquet").expanduser()
MAX_LEN = 200


def load_three_sample_users(sequences_path: Path) -> list[dict]:
    """Select 3 representative users: short (<200), medium (<200), and long (>200)."""
    table = pq.read_table(
        sequences_path,
        columns=["user_id", "train_tokens", "validation_token", "test_token"],
    )
    user_ids = table["user_id"].to_numpy()
    train_list = table["train_tokens"].combine_chunks()
    offsets = train_list.offsets.to_numpy(zero_copy_only=False)
    values = train_list.values.to_numpy(zero_copy_only=False)
    val_tokens = table["validation_token"].to_numpy()
    test_tokens = table["test_token"].to_numpy()

    lengths = np.diff(offsets)
    # Pick deterministic users: first user with len<50, first with 50<=len<200, first with len>250
    idx_short = int(np.flatnonzero(lengths < 50)[0])
    idx_med = int(np.flatnonzero((lengths >= 50) & (lengths < 200))[0])
    idx_long = int(np.flatnonzero(lengths > 250)[0])

    samples = []
    for idx in (idx_short, idx_med, idx_long):
        s, e = int(offsets[idx]), int(offsets[idx + 1])
        train = values[s:e].astype(int).tolist()
        val = int(val_tokens[idx])
        test = int(test_tokens[idx])
        samples.append(
            {
                "row_idx": idx,
                "user_id": int(user_ids[idx]),
                "train_tokens": train,
                "validation_token": val,
                "test_token": test,
                "expected_test_history_full": train + [val],
                "expected_test_history_truncated_200": (train + [val])[-MAX_LEN:],
            }
        )
    return samples


def write_three_col_benchmark(base_dir: Path, name: str, samples: list[dict]) -> None:
    ds_dir = base_dir / name
    ds_dir.mkdir(parents=True, exist_ok=True)
    header = "user_id:token\titem_id:token\ttimestamp:float\n"
    with (
        open(ds_dir / f"{name}.train.inter", "w", encoding="utf-8") as ftr,
        open(ds_dir / f"{name}.valid.inter", "w", encoding="utf-8") as fva,
        open(ds_dir / f"{name}.test.inter", "w", encoding="utf-8") as fte,
    ):
        ftr.write(header)
        fva.write(header)
        fte.write(header)
        for u in samples:
            uid = u["user_id"]
            for ts, item in enumerate(u["train_tokens"], start=1):
                ftr.write(f"{uid}\t{item}\t{ts}\n")
            L = len(u["train_tokens"])
            fva.write(f"{uid}\t{u['validation_token']}\t{L + 1}\n")
            fte.write(f"{uid}\t{u['test_token']}\t{L + 2}\n")


def write_single_inter(base_dir: Path, name: str, samples: list[dict]) -> None:
    ds_dir = base_dir / name
    ds_dir.mkdir(parents=True, exist_ok=True)
    header = "user_id:token\titem_id:token\ttimestamp:float\n"
    with open(ds_dir / f"{name}.inter", "w", encoding="utf-8") as f:
        f.write(header)
        for u in samples:
            uid = u["user_id"]
            full_seq = u["train_tokens"] + [u["validation_token"], u["test_token"]]
            for ts, item in enumerate(full_seq, start=1):
                f.write(f"{uid}\t{item}\t{ts}\n")


def write_preaug_seq_benchmark(base_dir: Path, name: str, samples: list[dict]) -> None:
    ds_dir = base_dir / name
    ds_dir.mkdir(parents=True, exist_ok=True)
    header = "user_id:token\titem_id_list:token_seq\titem_id:token\n"
    with (
        open(ds_dir / f"{name}.train.inter", "w", encoding="utf-8") as ftr,
        open(ds_dir / f"{name}.valid.inter", "w", encoding="utf-8") as fva,
        open(ds_dir / f"{name}.test.inter", "w", encoding="utf-8") as fte,
    ):
        ftr.write(header)
        fva.write(header)
        fte.write(header)
        for u in samples:
            uid = u["user_id"]
            tr = u["train_tokens"]
            for i in range(1, len(tr)):
                hist = tr[max(0, i - MAX_LEN) : i]
                ftr.write(f"{uid}\t{' '.join(map(str, hist))}\t{tr[i]}\n")
            val_hist = tr[-MAX_LEN:]
            fva.write(f"{uid}\t{' '.join(map(str, val_hist))}\t{u['validation_token']}\n")
            test_hist = (tr + [u["validation_token"]])[-MAX_LEN:]
            fte.write(f"{uid}\t{' '.join(map(str, test_hist))}\t{u['test_token']}\n")


def inspect_sasrec_test_loader(
    config: Config,
    dataset,
    test_data,
    samples_by_uid: dict[int, dict],
) -> dict:
    """Inspect exact sequences fed into SASRec.full_sort_predict during test eval."""
    model = get_model(config["model"])(config, test_data._dataset).to(config["device"])
    model.eval()
    captured = {}
    history_indices_seen = []

    for batched_data in test_data:
        interaction, history_index, positive_u, positive_i = batched_data
        history_indices_seen.append(history_index is not None)
        # Run actual SASRec forward to confirm shape and consumption
        with torch.no_grad():
            scores = model.full_sort_predict(interaction.to(config["device"]))
        uids = dataset.id2token("user_id", interaction["user_id"].cpu().numpy())
        seqs = interaction["item_id_list"].cpu().numpy()
        lens = interaction["item_length"].cpu().numpy()
        targets = dataset.id2token("item_id", interaction["item_id"].cpu().numpy())
        for row_i, uid_str in enumerate(uids):
            uid = int(uid_str)
            seq_len = int(lens[row_i])
            raw_seq_ids = seqs[row_i][:seq_len]
            seq_tokens = [int(t) for t in dataset.id2token("item_id", raw_seq_ids)]
            target_token = int(targets[row_i])
            expected = samples_by_uid[uid]["expected_test_history_truncated_200"]
            expected_target = samples_by_uid[uid]["test_token"]
            captured[uid] = {
                "seq_len_consumed": seq_len,
                "first_5_consumed": seq_tokens[:5],
                "last_5_consumed": seq_tokens[-5:],
                "expected_last_5": expected[-5:],
                "target_consumed": target_token,
                "expected_target": expected_target,
                "exact_sequence_match": seq_tokens == expected,
                "exact_target_match": target_token == expected_target,
                "scores_shape": list(scores.shape),
            }

    return {
        "history_masking_passed_by_dataloader": any(history_indices_seen),
        "users": captured,
    }


def main() -> None:
    samples = load_three_sample_users(SEQUENCES_PATH)
    samples_by_uid = {u["user_id"]: u for u in samples}
    print("Sampled 3 users from sequences.parquet:")
    for u in samples:
        print(
            f"  user_id={u['user_id']}: len(train)={len(u['train_tokens'])}, "
            f"val={u['validation_token']}, test={u['test_token']}, "
            f"expected_test_hist_len={len(u['expected_test_history_truncated_200'])}"
        )

    report = {
        "sampled_users": [
            {
                "user_id": u["user_id"],
                "train_len": len(u["train_tokens"]),
                "validation_token": u["validation_token"],
                "test_token": u["test_token"],
            }
            for u in samples
        ]
    }

    tmp_root = Path(tempfile.mkdtemp(prefix="recbole_hist_check_"))
    try:
        # 1. SASRec with 3-column benchmark_filename
        write_three_col_benchmark(tmp_root, "toy3col", samples)
        cfg1 = Config(
            model="SASRec",
            dataset="toy3col",
            config_dict={
                "data_path": str(tmp_root),
                "benchmark_filename": ["train", "valid", "test"],
                "load_col": {"inter": ["user_id", "item_id", "timestamp"]},
                "MAX_ITEM_LIST_LENGTH": MAX_LEN,
                "eval_args": {"order": "TO", "mode": "full"},
                "repeatable": True,
                "loss_type": "CE",
                "train_neg_sample_args": None,
                "use_gpu": False,
                "state": "ERROR",
            },
        )
        try:
            _ = create_dataset(cfg1)
            report["test1_sasrec_3col_benchmark"] = {"status": "unexpected_success"}
        except Exception as exc:
            report["test1_sasrec_3col_benchmark"] = {
                "status": "failed_as_expected",
                "exception_type": type(exc).__name__,
                "exception_message": str(exc),
            }

        # 2. SASRec with pre-augmented sequential benchmark_filename
        write_preaug_seq_benchmark(tmp_root, "toyseqbench", samples)
        cfg2 = Config(
            model="SASRec",
            dataset="toyseqbench",
            config_dict={
                "data_path": str(tmp_root),
                "benchmark_filename": ["train", "valid", "test"],
                "load_col": {"inter": ["user_id", "item_id_list", "item_id"]},
                "alias_of_item_id": ["item_id_list"],
                "MAX_ITEM_LIST_LENGTH": MAX_LEN,
                "seq_len": {"item_id_list": MAX_LEN},
                "eval_args": {"order": "TO", "mode": "full"},
                "repeatable": True,
                "loss_type": "CE",
                "train_neg_sample_args": None,
                "use_gpu": False,
                "state": "ERROR",
            },
        )
        init_seed(42, True)
        ds2 = create_dataset(cfg2)
        _, _, test_data2 = data_preparation(cfg2, ds2)
        report["test2_sasrec_preaug_benchmark"] = inspect_sasrec_test_loader(
            cfg2, ds2, test_data2, samples_by_uid
        )

        # 3. SASRec with single .inter + data_augmentation() + LS: valid_and_test
        write_single_inter(tmp_root, "toysingle", samples)
        cfg3 = Config(
            model="SASRec",
            dataset="toysingle",
            config_dict={
                "data_path": str(tmp_root),
                "load_col": {"inter": ["user_id", "item_id", "timestamp"]},
                "MAX_ITEM_LIST_LENGTH": MAX_LEN,
                "eval_args": {
                    "split": {"LS": "valid_and_test"},
                    "order": "TO",
                    "group_by": "user",
                    "mode": "full",
                },
                "repeatable": True,
                "loss_type": "CE",
                "train_neg_sample_args": None,
                "use_gpu": False,
                "state": "ERROR",
            },
        )
        init_seed(42, True)
        ds3 = create_dataset(cfg3)
        _, _, test_data3 = data_preparation(cfg3, ds3)
        report["test3_sasrec_single_file_data_aug"] = inspect_sasrec_test_loader(
            cfg3, ds3, test_data3, samples_by_uid
        )

        # 4. BPR with 3-column benchmark_filename: confirm history masking at valid & test
        cfg4 = Config(
            model="BPR",
            dataset="toy3col",
            config_dict={
                "data_path": str(tmp_root),
                "benchmark_filename": ["train", "valid", "test"],
                "load_col": {"inter": ["user_id", "item_id"]},
                "eval_args": {"mode": "full"},
                "repeatable": False,
                "use_gpu": False,
                "state": "ERROR",
            },
        )
        init_seed(42, True)
        ds4 = create_dataset(cfg4)
        _, valid_data4, test_data4 = data_preparation(cfg4, ds4)
        bpr_check = {"valid": {}, "test": {}}
        for phase_name, loader in (("valid", valid_data4), ("test", test_data4)):
            for user_df, history_index, positive_u, positive_i in loader:
                hist_u, hist_i = history_index
                uids = ds4.id2token("user_id", user_df["user_id"].cpu().numpy())
                for row_i, uid_str in enumerate(uids):
                    uid = int(uid_str)
                    masked_ids = hist_i[hist_u == row_i].cpu().numpy()
                    masked_tokens = sorted(int(t) for t in ds4.id2token("item_id", masked_ids))
                    pos_ids = positive_i[positive_u == row_i].cpu().numpy()
                    pos_tokens = [int(t) for t in ds4.id2token("item_id", pos_ids)]
                    if phase_name == "valid":
                        expected_mask = sorted(samples_by_uid[uid]["train_tokens"])
                        expected_pos = [samples_by_uid[uid]["validation_token"]]
                    else:
                        expected_mask = sorted(
                            samples_by_uid[uid]["train_tokens"]
                            + [samples_by_uid[uid]["validation_token"]]
                        )
                        expected_pos = [samples_by_uid[uid]["test_token"]]
                    bpr_check[phase_name][uid] = {
                        "masked_count": len(masked_tokens),
                        "expected_masked_count": len(expected_mask),
                        "exact_mask_match": masked_tokens == expected_mask,
                        "target": pos_tokens,
                        "expected_target": expected_pos,
                        "exact_target_match": pos_tokens == expected_pos,
                    }
        report["test4_bpr_3col_benchmark_masking"] = bpr_check
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    print("\n=== History Semantics Verification Report ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
