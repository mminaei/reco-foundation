"""Run an unmodified RecBole 1.2.1 training + full-catalog evaluation job.

Enforces full-catalog evaluation (aborts if any sampled evaluation mode is
detected), records exact dataset/split counts and wall-clock runtime, and writes
a JSON summary alongside RecBole's logs.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from logging import getLogger
from pathlib import Path

# PyTorch >=2.6 defaults torch.load(..., weights_only=True), which rejects
# RecBole's pickled Config object inside best-checkpoint .pth files.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import recbole
import torch
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.utils import get_model, get_trainer, init_logger, init_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to RecBole YAML config file.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Optional path to save JSON summary of metrics and timings.",
    )
    parser.add_argument(
        "--epochs-override",
        type=int,
        default=None,
        help="Optional override for epochs (e.g., 1 for timing probe).",
    )
    return parser.parse_args()


def assert_full_catalog_eval(config: Config) -> None:
    """Hard guardrail: abort immediately if any sampled eval mode is configured."""
    eval_args = config["eval_args"]
    mode = eval_args["mode"]
    for phase in ("valid", "test"):
        phase_mode = mode[phase] if isinstance(mode, dict) else mode
        if phase_mode != "full":
            raise RuntimeError(
                f"INVALID EVAL MODE for {phase}: {phase_mode!r}. "
                "Only full-catalog ranking ('full') is allowed."
            )
        neg_args = config[f"{phase}_neg_sample_args"]
        if neg_args.get("sample_num") != "none":
            raise RuntimeError(
                f"INVALID {phase}_neg_sample_args: {neg_args!r}. "
                "Sampled evaluation is forbidden."
            )


def main() -> None:
    t_start = time.perf_counter()
    args = parse_args()
    if not args.config.is_file():
        raise FileNotFoundError(f"Config not found: {args.config}")

    overrides = {}
    if args.epochs_override is not None:
        overrides["epochs"] = args.epochs_override

    config = Config(config_file_list=[str(args.config)], config_dict=overrides or None)
    assert_full_catalog_eval(config)

    init_seed(config["seed"], config["reproducibility"])
    init_logger(config)
    logger = getLogger()
    logger.info(f"RecBole version: {recbole.__version__}")
    logger.info(f"PyTorch version: {torch.__version__}")
    logger.info(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    logger.info(config)

    t_data0 = time.perf_counter()
    dataset = create_dataset(config)
    logger.info(dataset)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    data_prep_sec = time.perf_counter() - t_data0
    logger.info(f"Data load + preparation time: {data_prep_sec:.2f}s")

    # Verify full-sort eval loaders explicitly
    from recbole.data.dataloader import FullSortEvalDataLoader

    if not isinstance(valid_data, FullSortEvalDataLoader):
        raise RuntimeError(f"valid_data is {type(valid_data)}, expected FullSortEvalDataLoader")
    if not isinstance(test_data, FullSortEvalDataLoader):
        raise RuntimeError(f"test_data is {type(test_data)}, expected FullSortEvalDataLoader")

    init_seed(config["seed"] + config["local_rank"], config["reproducibility"])
    model = get_model(config["model"])(config, train_data._dataset).to(config["device"])
    logger.info(model)

    trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, model)

    t_fit0 = time.perf_counter()
    best_valid_score, best_valid_result = trainer.fit(
        train_data, valid_data, saved=True, show_progress=config["show_progress"]
    )
    fit_sec = time.perf_counter() - t_fit0

    t_test0 = time.perf_counter()
    test_result = trainer.evaluate(
        test_data, load_best_model=True, show_progress=config["show_progress"]
    )
    test_sec = time.perf_counter() - t_test0
    total_sec = time.perf_counter() - t_start

    logger.info(f"best valid: {best_valid_result}")
    logger.info(f"test result: {test_result}")
    logger.info(
        f"Timings: data_prep={data_prep_sec:.2f}s, fit={fit_sec:.2f}s, "
        f"test={test_sec:.2f}s, total={total_sec:.2f}s"
    )

    summary = {
        "recbole_version": recbole.__version__,
        "torch_version": torch.__version__,
        "model": config["model"],
        "dataset": config["dataset"],
        "config_path": str(args.config),
        "eval_args": config["eval_args"],
        "repeatable": config["repeatable"],
        "user_num_incl_pad": int(dataset.user_num),
        "item_num_incl_pad": int(dataset.item_num),
        "train_inter_num": int(len(train_data._dataset)),
        "valid_inter_num": int(len(valid_data._dataset)),
        "test_inter_num": int(len(test_data._dataset)),
        "best_valid_score": float(best_valid_score),
        "best_valid_result": {k: float(v) for k, v in best_valid_result.items()},
        "test_result": {k: float(v) for k, v in test_result.items()},
        "saved_model_file": str(trainer.saved_model_file),
        "timings_seconds": {
            "data_prep": round(data_prep_sec, 2),
            "fit": round(fit_sec, 2),
            "test": round(test_sec, 2),
            "total": round(total_sec, 2),
        },
    }
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== RecBole Run Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
