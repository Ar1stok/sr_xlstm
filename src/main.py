"""Pretrain entry point: RuYouTube."""

import logging

import hydra
from omegaconf import DictConfig, OmegaConf

from data.datasets import build_eval_dataset, build_train_dataset
from utils.pipeline_setup import (assert_run_mode, build_lm_decoder,
                                  build_model, build_tokenizer, build_trainer,
                                  save_used_config)

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    """Run pretrain."""
    logger.info("\n%s", OmegaConf.to_yaml(cfg))
    assert_run_mode(cfg, "train")

    tokenizer, vocab_size, blank_id = build_tokenizer(cfg)

    train_dataset = build_train_dataset(cfg)
    logger.info("train_dataset init")
    eval_dataset = build_eval_dataset(cfg)
    logger.info("eval_dataset init")

    model = build_model(cfg, vocab_size)
    lm_decoder = build_lm_decoder(cfg, tokenizer)
    trainer = build_trainer(
        cfg, model, tokenizer, blank_id,
        train_dataset, eval_dataset, lm_decoder,
    )

    save_used_config(cfg)
    resume_from_checkpoint = cfg.get("resume_from_checkpoint") or None
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.evaluate()
    trainer.save_model()


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
