"""General steps for building a pipeline for ``main*.py`` entry points."""

import json
import logging
import os
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf
from safetensors.torch import load_file
from transformers import AutoTokenizer

from trainer import TrainerxLSTM
from utils.metrics import KenLmDecoder, call_compute_metrics

logger = logging.getLogger(__name__)


def assert_run_mode(cfg: DictConfig, expected: str) -> None:
    """Checks that the entry point matches ``run_mode``.

    Args:
        cfg: The full Hydra configuration.
        expected: The expected mode (``train`` / ``eval`` / ``loss_scan``).

    Raises:
        ValueError: If ``run_mode`` does not match ``expected``.
    """
    mode = cfg.get("run_mode", "train")
    if mode != expected:
        raise ValueError(
            f"run_mode={mode!r}, expected {expected!r}. "
            "Entry points: main.py - pretrain, "
            "main_loss_scan.py - loss scan, main_eval.py - eval."
        )


def build_tokenizer(cfg: DictConfig):
    """Loads the tokenizer and reads the vocab size and blank id.

    Returns:
        A tuple ``(tokenizer, vocab_size, blank_id)``.
    """
    tokenizer = AutoTokenizer.from_pretrained(cfg.datasets.tokenizer_path)
    vocab_size = len(tokenizer)
    blank_id = tokenizer.convert_tokens_to_ids(cfg.datasets.blank_token)
    logger.info("Vocab Size: %s | blank_id: %s", vocab_size, blank_id)
    return tokenizer, vocab_size, blank_id


def build_model(cfg: DictConfig, vocab_size: int):
    """Creates a model and (optionally) loads weights from ``checkpoint_dir``."""
    model = hydra.utils.instantiate(cfg.models, num_classes=vocab_size)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    logger.info("Total number of parameters: %s", f"{total_params:,}")
    logger.info("Trainable parameters: %s", f"{trainable_params:,}")

    # Weight initialization: checkpoint_dir=null -> training from scratch.
    checkpoint = cfg.get("checkpoint_dir")
    if checkpoint:
        state = load_file(f"{checkpoint}/model.safetensors")
        model.load_state_dict(state, strict=True)
        logger.info("Model state loaded from %s", checkpoint)
    else:
        logger.info("checkpoint_dir not specified; training from scratch")
    return model


def build_lm_decoder(cfg: DictConfig, tokenizer):
    """Compiles the beam/KenLM decoder for evaluation (``None`` = greedy)."""
    lm_decoder = None
    lm_cfg = cfg.get("lm_decoder", {})
    mode = lm_cfg.get("mode")
    if mode is None:
        # Backward compatibility: enabled=true -> beam_lm, otherwise greedy.
        mode = "beam_lm" if lm_cfg.get("enabled") else "greedy"

    if mode in ("beam", "beam_lm"):
        kenlm_path = (
            lm_cfg.get("kenlm_model_path") if mode == "beam_lm" else None
        )
        if mode == "beam_lm" and not (
            kenlm_path and os.path.isfile(kenlm_path)
        ):
            logger.warning(
                "KenLM not found (%s) - greedy decoding", kenlm_path
            )
        else:
            lm_decoder = KenLmDecoder(
                tokenizer,
                kenlm_model_path=kenlm_path,
                unigrams_path=(
                    lm_cfg.get("unigrams_path") if kenlm_path else None
                ),
                alpha=lm_cfg.get("alpha", 0.5),
                beta=lm_cfg.get("beta", 1.0),
                num_processes=lm_cfg.get("num_processes", 1),
                beam_width=lm_cfg.get("beam_width", 100),
            )
            logger.info(
                "Decoder (%s) is ready",
                "beam+KenLM" if kenlm_path else "beam",
            )
    elif mode != "greedy":
        raise ValueError(
            f"lm_decoder.mode must be greedy/beam/beam_lm, "
            f"received {mode!r}"
        )
    return lm_decoder


def build_trainer(cfg: DictConfig, model, tokenizer, blank_id: int,
                  train_dataset, eval_dataset, lm_decoder):
    """Creates a ``TrainerxLSTM`` with arguments, a collator, and metrics."""
    training_args = hydra.utils.instantiate(cfg.trainer.training_args)
    data_collator = hydra.utils.instantiate(cfg.trainer.data_collator)

    compute_metrics = call_compute_metrics(
        tokenizer, blank_id=blank_id, lm_decoder=lm_decoder
    )

    # We retrieve the noise for the MFCC from the “curriculum” stage, if it is specified there.
    alpha = cfg.curriculum.get("alpha", cfg.alpha)

    trainer = TrainerxLSTM(
        model=model,
        lr_args=cfg.trainer.lr_scheduler,
        blank_id=blank_id,
        debug=cfg.debug,
        alpha=alpha,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        processing_class=tokenizer,
    )

    trainer.compute_metrics = call_compute_metrics(
        tokenizer, blank_id=blank_id, lm_decoder=lm_decoder,
        input_lengths_getter=lambda: trainer.eval_input_lengths,
    )
    return trainer


def save_used_config(cfg: DictConfig) -> None:
    """Saves the configuration used to the startup directory."""
    cfg_path = Path(cfg.output_dir) / "used_config.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, cfg_path)
    logger.info("Saved config to %s", cfg_path)


def save_eval_metrics(cfg: DictConfig, metrics: dict) -> None:
    """Saves eval metrics to ``<run_dir>/eval_metrics.json``."""
    metrics_path = Path(cfg.output_dir) / "eval_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, default=float),
        encoding="utf-8",
    )
    logger.info("Saved eval metrics to %s", metrics_path)
