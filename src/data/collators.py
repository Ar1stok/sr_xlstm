"""Compiling Batches for CTC-Based ASR Training.

Public API:
    DataCollatorASRWithPadding: MFCC padding + tags and metadata packaging.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)

__all__ = ["DataCollatorASRWithPadding"]


@dataclass
class DataCollatorASRWithPadding:
    """Pads MFCC features and CTC labels to the maximum length in the batch.

    Additionally, it packs metadata (WAV path and duration) into
    tensors: these are used by loss scan to write CSV files without
    re-accessing the dataset.

    Attributes:
        fixed_n_mfcc: Expected number of MFCC coefficients (feature axis).
        padding_value: Time-based padding value for MFCC.
        labels_pad_token_id: Ignore index for label padding (CTC).
        pad_to_multiple_of: Multiple of the audio length (None/1 — no padding).
        pad_to_multiple_of_labels: Multiple of the label length.
    """

    fixed_n_mfcc: int = 13
    padding_value: float = 0.0
    labels_pad_token_id: int = -100
    pad_to_multiple_of: Optional[int] = 8
    pad_to_multiple_of_labels: Optional[int] = 8

    def _pad_to_multiple(
        self,
        length: int,
        multiple: Optional[int] = None
    ) -> int:
        """Rounds the length up to the nearest of ``multiple``.

        Args:
            length: Initial length.
            multiple: Multiplicity; default ``self.pad_to_multiple_of``.

        Returns:
            Aligned length (no less than the original).
        """
        if multiple is None:
            multiple = getattr(self, "pad_to_multiple_of", None) or 1
        if multiple > 1:
            length = ((length + multiple - 1) // multiple) * multiple
        return length

    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """Collects a batch from the examples provided by the dataset.

        Args:
            batch: Examples with fields ``input_values`` (T, n_mfcc) and
                ``input_ids``; optional ``wav_path`` and ``duration_sec``.

        Returns:
            Dictionary of Tensors: ``input_values`` (B, T, n_mfcc),
            ``input_ids`` (B, L), ``attention_mask`` (B, T),
            ``input_lengths`` (B,), ``targets_lengths`` (B,),
            ``wav_path_tensor`` (B, max_path_len) и
            ``duration_sec_tensor`` (B,).

        Raises:
            RuntimeError: If the batch is empty.
            ValueError: If the MFCC format is not (T, fixed_n_mfcc).
        """
        if not batch:
            raise RuntimeError("Batch is empty!")

        input_values_list = []
        labels_list = []
        input_lengths = []
        targets_lengths = []

        # Metadata for loss scan
        wav_paths_raw = []
        durations = []

        for example in batch:
            input_features = example["input_values"]
            if isinstance(input_features, torch.Tensor):
                input_features = input_features.numpy()
            input_features = np.array(input_features, dtype="float32")

            if input_features.ndim != 2 or input_features.shape[1] != self.fixed_n_mfcc:
                raise ValueError(
                    f"Expected (T, {self.fixed_n_mfcc}), received {input_features.shape}"
                )

            label_ids = np.array(example["input_ids"], dtype="int64")

            input_values_list.append(input_features)  # (T, n_mfcc)
            input_lengths.append(input_features.shape[0])
            labels_list.append(label_ids)
            targets_lengths.append(len(label_ids))

            # Metadata for loss scan
            wav_paths_raw.append(example.get("wav_path", "unknown"))
            durations.append(float(example.get("duration_sec", 0.0)))

        # --- ENCODING STRINGS INTO TENSORS ---
        encoded_paths = [[ord(c) for c in path] for path in wav_paths_raw]
        max_path_len = max(len(p) for p in encoded_paths)

        padded_paths = torch.zeros((len(batch), max_path_len), dtype=torch.long)
        for i, path_codes in enumerate(encoded_paths):
            padded_paths[i, :len(path_codes)] = torch.tensor(path_codes, dtype=torch.long)
        # -----------------------------------

        # Maximum lengths with alignment
        max_time = self._pad_to_multiple(
            max(input_lengths), self.pad_to_multiple_of
        )
        max_label = self._pad_to_multiple(
            max(targets_lengths), self.pad_to_multiple_of_labels
        )

        # Padding audio: (B, T, n_mfcc)
        padded_audio = torch.full(
            (len(batch), max_time, self.fixed_n_mfcc),
            self.padding_value,
            dtype=torch.float32,
        )
        attention_mask = torch.zeros(
            (len(batch), max_time), dtype=torch.long
        )

        for i, input_features in enumerate(input_values_list):
            t = input_features.shape[0]
            padded_audio[i, :t] = torch.from_numpy(input_features)
            attention_mask[i, :t] = 1

        # Padding labels: (B, L)
        padded_labels = torch.full(
            (len(batch), max_label),
            self.labels_pad_token_id,
            dtype=torch.long,
        )
        for i, lbl in enumerate(labels_list):
            l = len(lbl)
            padded_labels[i, :l] = torch.from_numpy(lbl)

        return {
            "input_values": padded_audio,                                        # (B, T, n_mfcc)
            "input_ids": padded_labels,                                          # (B, L)
            "attention_mask": attention_mask,                                    # (B, T)
            "input_lengths": torch.tensor(input_lengths, dtype=torch.long),      # (B,)
            "targets_lengths": torch.tensor(targets_lengths, dtype=torch.long),  # (B,)
            "wav_path_tensor": padded_paths,                                     # (B, max_path_len) Metadata
            "duration_sec_tensor": torch.tensor(durations, dtype=torch.float32), # Metadata
        }
