"""Data access: stream the “train” from a ZIP file and the “eval” from a Parquet file.

Public API:
    ZipAudioDataset      - an iterative dataset based on ZIP segments of the corpus;
    load_from_parquet    - loads the eval dataset from Parquet;
    build_zip_list       - specifies which corpus parts to include in training;
    resolve_loss_scan    - path to the loss index for the curriculum filter;
    build_train_dataset  - train dataset based on the datasets and curriculum configurations;
    build_eval_dataset   - evaluation dataset based on the datasets configuration;
    build_scan_dataset   - dataset for run_mode=loss_scan (train/eval).
"""

from __future__ import annotations

import glob
import io
import logging
import os
import random
import zipfile
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torchaudio
from datasets import Dataset, DatasetDict, load_dataset
from omegaconf import OmegaConf
from torch.utils.data import IterableDataset
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

__all__ = [
    "ZipAudioDataset",
    "load_from_parquet",
    "build_zip_list",
    "resolve_loss_scan",
    "build_train_dataset",
    "build_eval_dataset",
    "build_scan_dataset",
]


def _read_loss_index(path: str) -> pd.DataFrame:
    """Reads a loss index (CSV format).

    Args:
        path: Path to a CSV/TSV file containing the columns ``wav_path``, ``duration_sec``, and ``loss``.

    Returns:
        A DataFrame with the three required columns.

    Raises:
        ValueError: If the header contains neither commas nor tabs.
    """
    with open(path, "r", encoding="utf-8") as handle:
        header = handle.readline()

    if "," in header:
        sep = ","
    elif "\t" in header:
        sep = "\t"
        logger.warning(
            "The %s loss index in the old TSV format; the canonical format is CSV",
            path,
        )
    else:
        raise ValueError(f"Unable to identify the separator in {path}: {header!r}")

    return pd.read_csv(path, sep=sep, usecols=["wav_path", "duration_sec", "loss"])


class ZipAudioDataset(IterableDataset):
    """Streaming dataset: reads wav/txt files directly from the corpus ZIP archives.

    Only a buffer containing ``buffer_size`` samples is kept in memory, which
    is sorted by duration (and shuffled if ``shuffle=True``).
    MFCCs are computed on the fly using the same transform as during training
    (without normalization—this is a requirement of the streaming model).

    Attributes:
        zip_path: Directory containing the corpus ZIP parts.
        zip_list: Names of the archives used (``part_*.zip``).
        buffer_size: Size of the duration-sorted buffer.
        max_audio_seconds: Duration limit if no loss index is specified.
        max_tokens: Maximum transcription length in tokens.
        min_chars: Minimum transcription length in characters.
        loss_map: ``{wav_path: (duration_sec, loss)}`` from the loss index.
    """

    def __init__(
        self,
        zip_path: str,
        zip_list: List[str],
        buffer_size: int = 1024,
        tokenizer_path: str = "src/utils/tokenizer",
        loss_filter_csv: Optional[str] = None,
        max_loss_threshold: Optional[float] = None,
        min_loss_threshold: Optional[float] = None,
        mfcc_params: Optional[Dict[str, Any]] = None,
        max_audio_seconds: Optional[float] = None,
        max_tokens: Optional[int] = None,
        min_chars: int = 3,
        sample_rate: int = 16000,
        shuffle: bool = True,
        debug: bool = False,
    ):
        if not os.path.isdir(zip_path):
            raise ValueError(f"Directory does not exist: {zip_path}")

        self.zip_path = zip_path
        self.zip_list = [f for f in zip_list if f.endswith(".zip")]
        if not self.zip_list:
            raise ValueError("No .zip files found")

        missing = [
            f for f in self.zip_list
            if not os.path.isfile(os.path.join(zip_path, f))
        ]
        if missing:
            raise FileNotFoundError(f"Missing zip files: {missing}")

        self.buffer_size = buffer_size
        self.max_audio_seconds = max_audio_seconds
        self.max_tokens = max_tokens
        self.min_chars = min_chars
        self.max_loss_threshold = max_loss_threshold
        self.min_loss_threshold = min_loss_threshold
        self.sample_rate = sample_rate
        self.shuffle = shuffle
        self.debug = debug
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        self.loss_map = None

        if loss_filter_csv and os.path.isfile(loss_filter_csv):
            logger.info("Loading filter index from %s...", loss_filter_csv)
            df = _read_loss_index(loss_filter_csv)

            # Convert to a dictionary: {wav_path: (duration_sec, loss)}
            self.loss_map = dict(zip(df["wav_path"], zip(df["duration_sec"], df["loss"])))
            logger.info("Index successfully loaded. Total: %d", len(self.loss_map))
        else:
            logger.info("Loss filter not initialize")

        mfcc_params = mfcc_params or {}
        mfcc_params.setdefault("sample_rate", sample_rate)
        mfcc_params.setdefault("n_mfcc", 13)
        if "melkwargs" not in mfcc_params:
            mfcc_params["melkwargs"] = {
                "n_fft": 400,
                "win_length": 400,
                "hop_length": 160,
                "f_min": 0.0,
                "f_max": 8000.0,
                "n_mels": 32,
                "center": False,
                "normalized": False,
                "mel_scale": "slaney",
            }
        self.transform = torchaudio.transforms.MFCC(**mfcc_params)
        self.n_mfcc = mfcc_params["n_mfcc"]

        logger.info("ZipAudioDataset init done")

    def _mfcc_transform(
        self, wav_bytes: bytes
    ) -> Optional[Tuple[torch.Tensor, float]]:
        """Calculates MFCCs for a single WAV file.

        Args:
            wav_bytes: The contents of the WAV file.

        Returns:
            ``(mfcc, duration_sec)``, where mfcc is of type (T, n_mfcc),
            or ``None`` if the audio is invalid.
        """
        try:
            wav_io = io.BytesIO(wav_bytes)
            waveform, _ = torchaudio.load_with_torchcodec(
                wav_io, normalize=True
            )
        except (OSError, RuntimeError, ValueError) as e:
            logger.warning("Audio load error: %s", e)
            return None

        std = waveform.std().item()
        if std < 1e-8:
            return None

        duration_sec = waveform.shape[-1] / self.sample_rate

        mfcc = self.transform(waveform).squeeze(0)  # (n_mfcc, T)
        mfcc = mfcc.T                               # (T, n_mfcc)

        return mfcc, duration_sec

    def _tokenize(self, text: str) -> List[int]:
        """Encodes the transcription into token IDs, labeling “pad” as -100."""
        encoding = self.tokenizer(
            text,
            add_special_tokens=False,
            return_tensors=None
        )
        label_ids = np.array(encoding["input_ids"], dtype=np.int64)
        if self.tokenizer.pad_token_id is not None:
            label_ids[label_ids == self.tokenizer.pad_token_id] = -100
        return label_ids.tolist()

    def _iter_zip(self, zip_name: str, worker_id: int, num_workers: int):
        """Iterates through the examples in a single archive for a specific worker."""
        zip_path = os.path.join(self.zip_path, zip_name)

        with zipfile.ZipFile(zip_path, "r") as zf:
            file_list = sorted(zf.namelist())
            file_set = set(file_list)
            wav_files = [f for f in file_list if f.endswith(".wav")]

            for local_idx, wav_path in enumerate(wav_files):
                if num_workers > 1 and local_idx % num_workers != worker_id:
                    continue

                if self.loss_map is not None:
                    # If the file isn't in the CSV, we skip it
                    if wav_path not in self.loss_map:
                        continue

                    duration_from_csv, loss_from_csv = self.loss_map[wav_path]

                    if self.max_loss_threshold is not None and loss_from_csv > self.max_loss_threshold:
                        continue

                    if self.min_loss_threshold is not None and loss_from_csv < self.min_loss_threshold:
                        continue

                    if self.max_audio_seconds is not None and duration_from_csv > self.max_audio_seconds:
                        continue

                txt_path = wav_path.replace(".wav", ".txt")
                if txt_path not in file_set:
                    continue

                try:
                    with zf.open(wav_path) as wav_file:
                        wav_bytes = wav_file.read()

                    result = self._mfcc_transform(wav_bytes)
                    if result is None:
                        continue
                    mfcc, duration_sec = result

                    # Filter by Duration
                    if (
                        self.loss_map is None
                        and self.max_audio_seconds
                        and duration_sec > self.max_audio_seconds
                    ):
                        if self.debug:
                            logger.debug(
                            "Skip %.1fs > %ss: %s",
                            duration_sec,
                            self.max_audio_seconds,
                            wav_path,
                        )
                        continue

                    with zf.open(txt_path) as f:
                        text = f.read().decode("utf-8").strip()
                    if len(text) < self.min_chars:
                        continue

                    input_ids = self._tokenize(text)
                    if self.max_tokens and len(input_ids) > self.max_tokens:
                        continue

                    yield {
                        "input_values":  mfcc,          # (T, n_mfcc)
                        "input_ids":     input_ids,
                        "input_lengths": mfcc.shape[0],
                        "transcription": text,
                        "wav_path": wav_path,           # Path to the .wav file inside the .zip file (for Loss Scan)
                        "duration_sec": duration_sec,   # Duration in seconds (for loss scan)
                    }

                except (KeyError, OSError) as e:
                    logger.warning("Error %s: %s", wav_path, e)

    def __iter__(self):
        """It iterates through all parts of the body, sorting the buffer by duration."""
        worker_info = torch.utils.data.get_worker_info()
        worker_id = worker_info.id if worker_info else 0
        num_workers = worker_info.num_workers if worker_info else 1

        logger.info("Worker %s/%s started", worker_id, num_workers)

        # Shuffle zip files
        zip_list = self.zip_list.copy()
        if self.shuffle:
            random.shuffle(zip_list)

        buffer = []

        for zip_name in zip_list:
            for example in self._iter_zip(zip_name, worker_id, num_workers):
                buffer.append(example)

                # Sort by lenght
                if len(buffer) >= self.buffer_size:
                    if self.shuffle:
                        random.shuffle(buffer)
                    buffer.sort(key=lambda x: x["input_values"].shape[0])
                    yield from buffer
                    buffer = []

            # logger.info(f"Worker {worker_id}: done {zip_name}")

        if buffer:
            buffer.sort(key=lambda x: x["input_values"].shape[0])
            yield from buffer


def load_from_parquet(path: str, filename: Optional[str] = None) -> Dataset | DatasetDict:
    """Loads a Parquet dataset from a directory or a specific file.

    Without ``filename``, it searches for ``train.parquet``, ``valid.parquet``,
    ``test.parquet``, and loads the splits found. With ``filename``, it loads exactly
    one file as a ``Dataset`` — this is how the eval sets of stages are selected
    (``valid_small.parquet`` / ``valid.parquet`` / ``valid_all.parquet``).

    Args:
        path: Directory containing Parquet files.
        filename: A specific file within the directory. ``None`` means automatic determination
            based on split names.

    Returns:
        ``Dataset`` for a single file, ``DatasetDict`` for multiple splits.

    Raises:
        ValueError: If the Parquet files are not found.
        FileNotFoundError: If ``filename`` is specified but the file does not exist.
    """
    if filename:
        file_path = os.path.join(path, filename)
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"Eval parquet not found: {file_path}")
        return load_dataset("parquet", data_files={"valid": [file_path]}, split="valid")

    splits = ["train", "valid", "test"]
    data_files = {split: glob.glob(os.path.join(path, f"{split}.parquet"))
                  for split in splits}
    data_files = {k: v for k, v in data_files.items() if v}

    if not data_files:
        raise ValueError(f"No parquet files found in {path}")

    dataset = load_dataset("parquet", data_files=data_files)

    if len(data_files) > 1:
        return dataset
    return next(iter(dataset.values()))


def build_zip_list(parts: Mapping[str, Any]) -> List[str]:
    """Collects a list of zip file names from ``datasets.<name>.parts``.

    Supports two modes:

    * ``parts.list`` - an explicit list of names (takes precedence);
    * ``parts.start`` / ``parts.end`` / ``parts.exclude`` — a range
      of ``part_<i>.zip`` files with exclusions.

    File existence is not checked here: this is handled by
    :class:`ZipAudioDataset` so that errors are reported in a single location.

    Args:
        parts: The ``datasets.<name>.parts`` config node.

    Returns:
        A sorted list of archive names.

    Raises:
        ValueError: If ``parts.end < parts.start``.
    """
    explicit = parts.get("list")
    if explicit:
        return [str(name) for name in explicit]

    start = int(parts.get("start", 0))
    end = int(parts.get("end", 0))
    if end < start:
        raise ValueError(f"parts.end ({end}) < parts.start ({start})")

    exclude = {int(i) for i in (parts.get("exclude") or [])}
    return [f"part_{i}.zip" for i in range(start, end + 1) if i not in exclude]


def resolve_loss_scan(cfg) -> Optional[str]:
    """Returns the path to the loss index or ``None``.

    Priority: ``curriculum.loss_scan`` -> ``datasets.loss_scan``.
    If a path is specified but the file does not exist, an error is raised: silently disabling
    loss filtering subtly changes the composition of the data.

    Args:
        cfg: Full Hydra configuration.

    Returns:
        The path to the TSV file containing the losses, or ``None`` if filtering is disabled.

    Raises:
        FileNotFoundError: If a path is specified but the file does not exist.
    """
    path = cfg.curriculum.get("loss_scan") or cfg.datasets.get("loss_scan")
    if not path:
        return None
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"loss_scan not found: {path}."
        )
    return str(path)


def build_train_dataset(cfg) -> ZipAudioDataset:
    """Creates a train dataset based on the corpus manifest and the current curriculum stage.

    Args:
        cfg: Full Hydra configuration.

    Returns:
        A configured :class:`ZipAudioDataset`.
    """
    ds = cfg.datasets

    zip_list = build_zip_list(ds.parts)
    logger.info(
        "train: %d zip-частей (%s ... %s)",
        len(zip_list), zip_list[0], zip_list[-1],
    )

    text_cfg = ds.get("text") or {}
    mfcc_params = OmegaConf.to_container(ds.mfcc, resolve=True)

    # loss_filter=false scan mode required: Scan the entire enclosure without filtering.
    loss_csv = resolve_loss_scan(cfg) if cfg.curriculum.get("loss_filter", True) else None
    if loss_csv is None and not cfg.curriculum.get("loss_filter", True):
        logger.info("loss-filtering off (curriculum.loss_filter=false)")

    return ZipAudioDataset(
        zip_path=ds.root,
        zip_list=zip_list,
        buffer_size=cfg.curriculum.buffer_size,
        tokenizer_path=ds.tokenizer_path,
        loss_filter_csv=loss_csv,
        max_loss_threshold=cfg.curriculum.max_loss_threshold,
        min_loss_threshold=cfg.curriculum.min_loss_threshold,
        mfcc_params=mfcc_params,
        max_audio_seconds=cfg.curriculum.max_audio_seconds,
        max_tokens=cfg.curriculum.max_tokens,
        min_chars=text_cfg.get("min_chars", 3),
        sample_rate=ds.mfcc.sample_rate,
        shuffle=cfg.curriculum.shuffle,
        debug=cfg.debug,
    )


def build_eval_dataset(cfg):
    """Loads the eval dataset corresponding to the current stage of the curriculum.

    The file is selected as follows: ``curriculum.eval_parquet`` ->
    ``datasets.eval.parquet_file``. By default, the stages use
    ``valid_small.parquet`` / ``valid.parquet`` / ``valid_all.parquet``.

    Args:
        cfg: Full Hydra configuration.

    Returns:
        ``Dataset`` with columns ``transcription``, ``input_ids``,
        ``input_values`` (the first ``max_samples``, if necessary).

    Raises:
        ValueError: If ``datasets.eval.parquet_dir`` is not specified.
        FileNotFoundError: If the selected Parquet file does not exist.
    """
    eval_cfg = cfg.datasets.get("eval") or {}
    parquet_dir = eval_cfg.get("parquet_dir")
    if not parquet_dir:
        raise ValueError(
            "datasets.eval.parquet_dir not specified: eval set is required "
            "(см. conf/datasets/sova.yaml)."
        )

    parquet_file = cfg.curriculum.get("eval_parquet") or eval_cfg.get("parquet_file")
    logger.info("eval: %s", parquet_file or "automatic identification via catalog")
    dataset = load_from_parquet(path=parquet_dir, filename=parquet_file)
    sample = eval_cfg.get("sample")
    if sample and len(dataset) > int(sample):
        seed = int(eval_cfg.get("sample_seed", 42))
        total = len(dataset)
        dataset = dataset.shuffle(seed=seed).select(range(int(sample)))
        logger.info(
            "eval: random sample %s from %s (seed=%s)", sample, total, seed
        )
    max_samples = eval_cfg.get("max_samples")
    if max_samples and len(dataset) > int(max_samples):
        logger.info("eval: take first %s from %s samples", max_samples, len(dataset))
        dataset = dataset.select(range(int(max_samples)))
    return dataset


def build_scan_dataset(cfg):
    """Dataset for ``run_mode=loss_scan``: the train corpus or eval-parquet.

    The mode is specified by ``scan.dataset``:

    * ``train`` (default) — the entire train corpus without a loss filter
      (profile ``conf/curriculum/scan.yaml``);
    * ``eval`` — the validation parquet. The file is taken from ``scan.parquet_file``,
      otherwise from ``curriculum.eval_parquet`` → ``datasets.eval.parquet_file``.

    Args:
        cfg: Full Hydra configuration.

    Returns:
        :class:`ZipAudioDataset` for training or HF ``Dataset`` for evaluation.
    """
    scan_cfg = cfg.get("scan") or {}
    kind = scan_cfg.get("dataset", "train")
    if kind == "train":
        return build_train_dataset(cfg)
    if kind != "eval":
        raise ValueError(
            f"scan.dataset must be 'train' or 'eval', received: {kind!r}"
        )

    eval_cfg = cfg.datasets.get("eval") or {}
    parquet_dir = eval_cfg.get("parquet_dir")
    if not parquet_dir:
        raise ValueError(
            "datasets.eval.parquet_dir not specified: validation scan not possible"
            "(see conf/datasets/sova.yaml)."
        )

    parquet_file = (
        scan_cfg.get("parquet_file")
        or cfg.curriculum.get("eval_parquet")
        or eval_cfg.get("parquet_file")
    )
    logger.info("scan eval: %s", parquet_file or "automatic identification via catalog")
    dataset = load_from_parquet(path=parquet_dir, filename=parquet_file)
    max_samples = eval_cfg.get("max_samples")
    if max_samples and len(dataset) > int(max_samples):
        logger.info(
            "scan eval: take first %s from %s samples", max_samples, len(dataset)
        )
        dataset = dataset.select(range(int(max_samples)))
    return dataset
