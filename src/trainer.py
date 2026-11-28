"""Trainers for Wav2Vec2CTC and ASRxLSTM models"""
import csv
import logging
from functools import partial
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import Trainer
from transformers.optimization import get_scheduler
from transformers.trainer_utils import seed_worker

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class TrainerxLSTM(Trainer):
    """
    Custom Trainer for xLSTM models with CTC loss and noise injection.
    Extends HuggingFace Trainer for xLSTM ASR models.
    """
    def __init__(self, *args, lr_args, blank_id,
                 alpha: float = 0.0, debug: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.lr_args  = lr_args
        self.debug    = debug
        self.alpha    = alpha
        self.blank_id = blank_id
        self.eval_input_lengths = []
        self.ctc_loss = nn.CTCLoss(
            reduction="mean",
            zero_infinity=True,
            blank=blank_id
        )

    def get_train_dataloader(self):
        """DataLoader with balanced batches for ``BalancedMixDataset``.

        Source quotas per batch are specified in ``datasets.mix_balanced``;
        the remaining datasets (zip/parquet) are processed using the standard HF Trainer workflow.
        """
        try:
            # pylint: disable=import-outside-toplevel
            from data.finetune_datasets import (BalancedBatchSampler,
                                                BalancedMixDataset)
        except ImportError:  # fine-tune module no need for pretrain
            return super().get_train_dataloader()

        if not isinstance(self.train_dataset, BalancedMixDataset):
            return super().get_train_dataloader()

        max_batches = (
            self.args.max_steps
            if self.args.max_steps and self.args.max_steps > 0
            else None
        )
        sampler = BalancedBatchSampler(
            self.train_dataset,
            max_batches=max_batches,
            seed=self.args.seed,
        )
        dataloader = DataLoader(
            self.train_dataset,
            batch_sampler=sampler,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
            persistent_workers=(
                self.args.dataloader_persistent_workers
                and self.args.dataloader_num_workers > 0
            ),
            worker_init_fn=partial(
                seed_worker,
                num_workers=self.args.dataloader_num_workers,
                rank=self.args.process_index,
            ),
        )
        return self.accelerator.prepare(dataloader)

    def evaluate(self, *args, **kwargs):
        """Resets the accumulated lengths before each eval."""
        self.eval_input_lengths = []
        return super().evaluate(*args, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        device = next(model.parameters()).device

        input_values   = inputs["input_values"].to(device)  # (B, T, 13)
        labels         = inputs["input_ids"].to(device)     # (B, T_Lenght)
        attention_mask = inputs.get("attention_mask")
        input_lengths  = inputs["input_lengths"].to(device)
        target_lengths = inputs["targets_lengths"].to(device)

        outputs = model(input_values, attention_mask=attention_mask, labels=labels)
        logits = outputs["logits"] if isinstance(outputs, dict) else outputs

        log_probs = F.log_softmax(logits, dim=-1, dtype=torch.float32)

        mask    = labels != -100
        targets = labels[mask].long()

        # Lenght after ConvFrontend
        output_lengths = model.get_output_lengths(input_lengths)

        # CTC loss: (B, T, C) -> (T, B, C)
        loss = self.ctc_loss(
            log_probs.transpose(0, 1),
            targets,
            output_lengths,
            target_lengths,
        )

        outputs = {"logits": logits}

        return (loss, outputs) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        model.eval()
        inputs = self._prepare_inputs(inputs)
        input_lengths = inputs.get("input_lengths")
        if input_lengths is not None:
            self.eval_input_lengths.extend(
                input_lengths.detach().cpu().tolist()
            )

        with torch.no_grad():
            if prediction_loss_only:
                loss = self.compute_loss(model, inputs, return_outputs=False)
                return (loss.detach(), None, None)

            loss, outputs = self.compute_loss(model, inputs, return_outputs=True)

        loss   = loss.detach() if loss is not None else None
        logits = outputs["logits"].detach()
        labels = inputs.get("input_ids")
        if labels is not None:
            labels = labels.detach()

        # Removing the padding tail decoding
        input_lengths = inputs.get("input_lengths")
        if input_lengths is not None:
            output_lengths = model.get_output_lengths(input_lengths.to(logits.device))
            time_idx = torch.arange(logits.size(1), device=logits.device)
            pad_mask = time_idx[None, :] >= output_lengths[:, None]
            logits = logits.masked_fill(pad_mask.unsqueeze(-1), float("-inf"))
            logits[:, :, self.blank_id] = \
                logits[:, :, self.blank_id].masked_fill(pad_mask, 0.0)

        return (loss, logits, labels)

    def create_optimizer_and_scheduler(self, num_training_steps: int):
        if self.optimizer is None:
            decay_params = self.get_decay_parameter_names(self.model)
            grouped = [
                {
                    "params": [p for n, p in self.model.named_parameters()
                               if n in decay_params and p.requires_grad],
                    "weight_decay": self.args.weight_decay,
                },
                {
                    "params": [p for n, p in self.model.named_parameters()
                               if n not in decay_params and p.requires_grad],
                    "weight_decay": 0.0,
                },
            ]
            self.optimizer = torch.optim.AdamW(
                grouped,
                lr=self.args.learning_rate,
                eps=self.args.adam_epsilon,
            )

        if self.lr_scheduler is None:
            if self.lr_args.cyclic:
                self.lr_scheduler = torch.optim.lr_scheduler.CyclicLR(
                    self.optimizer,
                    base_lr=self.lr_args.base_lr,
                    max_lr=self.args.learning_rate,
                    step_size_up=self.lr_args.step_size_up,
                    step_size_down=self.lr_args.step_size_down,
                    mode=self.lr_args.mode,
                    cycle_momentum=False,
                )
            else:
                self.lr_scheduler = get_scheduler(
                    name=self.args.lr_scheduler_type,
                    optimizer=self.optimizer,
                    num_warmup_steps=self.args.get_warmup_steps(num_training_steps),
                    num_training_steps=num_training_steps,
                )

    @torch.no_grad()
    def scan_dataset_losses(
        self,
        dataset,
        output_csv_path: str,
        extra_columns: Optional[List[str]] = None,
        frame_shift_sec: float = 0.01,
    ):
        """Processes the dataset in batches and writes a CSV file with the columns ``wav_path, duration_sec, loss``.

        Supports two types of datasets:

        * ``ZipAudioDataset`` (train) — paths and durations are taken from the batch
          (``wav_path_tensor`` / ``duration_sec_tensor``);
        * HF ``Dataset`` (eval-parquet) — the Parquet file contains neither paths nor durations,
          so the id is the row index, and the duration is calculated as
          ``input_lengths * frame_shift_sec``.

        Args:
            dataset: ``ZipAudioDataset`` or HF ``Dataset``.
            output_csv_path: Where to write the CSV file.
            extra_columns: Additional columns from the ``dataset`` (e.g.,
                ``[“transcription”]``) that should be added to the CSV. For
                the train dataset, these are ignored (it has no ``column_names``).
            frame_shift_sec: The duration of a single MFCC frame in seconds
                (``hop_length / sample_rate``); required only for evaluation.
        """

        extra_columns = list(extra_columns or [])
        is_map_dataset = hasattr(dataset, "column_names")
        column_names = set(getattr(dataset, "column_names", []) or [])
        extra_data = {}
        for col in extra_columns:
            if col in column_names:
                extra_data[col] = dataset[col]
            else:
                logger.warning("scan: Column %r is not in the dataset - skip", col)

        self.model.eval()

        # Let's temporarily set the reduction to “none” to get a loss value as an example.
        original_reduction = self.ctc_loss.reduction
        self.ctc_loss.reduction = "none"

        dataloader = self.get_eval_dataloader(dataset)

        logger.info("Running Loss Scan... The results will be saved to: %s", output_csv_path)

        offset = 0
        with open(output_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, delimiter=",", lineterminator="\n")
            writer.writerow(["wav_path", "duration_sec", "loss", *extra_columns])

            for step, batch in enumerate(dataloader):
                wav_path_tensor = batch.get("wav_path_tensor")
                duration_tensor = batch.get("duration_sec_tensor")
                inputs = self._prepare_inputs(batch)
                batch_size = len(inputs["input_lengths"])

                if is_map_dataset:
                    wav_paths = [str(offset + i) for i in range(batch_size)]
                    durations = (
                        inputs["input_lengths"].float() * frame_shift_sec
                    ).cpu().tolist()
                else:
                    wav_paths = []
                    if wav_path_tensor is not None:
                        for codes in wav_path_tensor.cpu().tolist():
                            chars = [chr(c) for c in codes if c != 0]
                            wav_paths.append("".join(chars))
                    if not wav_paths:
                        wav_paths = [f"unknown_{step}_{i}" for i in range(batch_size)]
                    durations = (
                        duration_tensor.cpu().tolist()
                        if duration_tensor is not None
                        else [0.0] * batch_size
                    )

                # Loss as an example (reduction set to “none”).
                loss_tensor = self.compute_loss(self.model, inputs, return_outputs=False)
                losses = loss_tensor.cpu().tolist()
                target_lengths = inputs["targets_lengths"].cpu().tolist()

                for j, (wav_p, dur, raw_loss, tgt_len) in enumerate(
                    zip(wav_paths, durations, losses, target_lengths)
                ):
                    if tgt_len == 0 or raw_loss == float("inf") or raw_loss != raw_loss:
                        continue

                    # Normalize the loss by the number of tokens.
                    normalized_loss = raw_loss / tgt_len
                    row = [wav_p, f"{dur:.3f}", f"{normalized_loss:.6f}"]
                    for col in extra_columns:
                        values = extra_data.get(col)
                        row.append("" if values is None else str(values[offset + j]))
                    writer.writerow(row)

                offset += batch_size
                if step % 100 == 0:
                    f.flush()
                    logger.info("Batches processed: %d", step)

        # We are restoring the loss to its original configuration.
        self.ctc_loss.reduction = original_reduction
        logger.info("The dataset scan has been successfully completed!")
