"""Loss scan entry point: Processing the dataset and recording losses."""

import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from data.datasets import build_scan_dataset
from utils.pipeline_setup import (assert_run_mode, build_model,
                                  build_tokenizer, build_trainer)

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    """Scans the dataset using the model and writes CSV ``wav_path,duration_sec,loss``."""
    logger.info("\n%s", OmegaConf.to_yaml(cfg))
    assert_run_mode(cfg, "loss_scan")

    tokenizer, vocab_size, blank_id = build_tokenizer(cfg)

    scan_dataset = build_scan_dataset(cfg)
    model = build_model(cfg, vocab_size)

    # In scan mode, the eval set isn't needed, but HF Trainer requires it
    # when eval_strategy=steps — disable evaluation.
    cfg.trainer.training_args.eval_strategy = "no"

    trainer = build_trainer(
        cfg, model, tokenizer, blank_id,
        train_dataset=None, eval_dataset=None, lm_decoder=None,
    )

    output_csv = Path(cfg.scan.output)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    scan_kind = cfg.scan.get("dataset", "train")
    extra_columns = ["transcription"] if scan_kind == "eval" else None
    frame_shift_sec = (
        float(cfg.datasets.mfcc.melkwargs.hop_length)
        / float(cfg.datasets.mfcc.sample_rate)
    )
    trainer.scan_dataset_losses(
        dataset=scan_dataset,
        output_csv_path=str(output_csv),
        extra_columns=extra_columns,
        frame_shift_sec=frame_shift_sec,
    )
    logger.info("loss scan is ended: %s", output_csv)


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
