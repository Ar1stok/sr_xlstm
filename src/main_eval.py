"""Eval entry point: checkpoint evaluation on eval-parquet."""

import logging

import hydra
from omegaconf import DictConfig, OmegaConf

from data.datasets import build_eval_dataset
from utils.pipeline_setup import (assert_run_mode, build_lm_decoder,
                                  build_model, build_tokenizer, build_trainer,
                                  save_eval_metrics)

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    """Runs the checkpoint against the eval set and saves the metrics."""
    logger.info("\n%s", OmegaConf.to_yaml(cfg))
    assert_run_mode(cfg, "eval")

    tokenizer, vocab_size, blank_id = build_tokenizer(cfg)
    model = build_model(cfg, vocab_size)

    eval_dataset = build_eval_dataset(cfg)
    logger.info("eval_dataset init")

    lm_decoder = build_lm_decoder(cfg, tokenizer)
    trainer = build_trainer(
        cfg, model, tokenizer, blank_id,
        train_dataset=None, eval_dataset=eval_dataset,
        lm_decoder=lm_decoder,
    )

    metrics = trainer.evaluate()
    logger.info("Eval metrics: %s", metrics)
    save_eval_metrics(cfg, metrics)


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
