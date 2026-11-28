"""Offline data preprocessing: zip/pkl → Parquet with MFCCs and tokens.

This module is only needed for building datasets (the eval dataset from zip, Golos from pkl);
it is not involved in the training loop. It can also be run as a CLI:

    python -m data.preprocessing zip \
        --zip /storage0/kpa/datasets/speech/sova/RuYouTube/part_37.zip \
        --out ./ruyoutube_data/eval_part_mfcc --name valid --max-audio-seconds 6

    python -m data.preprocessing pkl \
        --input ./golos/train_pkl --out ./golos_pq/train --recursive
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import pickle
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import soundfile as sf
import torch
import torchaudio.transforms as T
from datasets import Audio, Dataset, DatasetDict, Features, Value
from torchcodec.decoders import AudioDecoder
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

__all__ = [
    "to_mfcc",
    "tokenize_labels",
    "save_parquet",
    "zip_to_parquet",
    "pkl_to_parquet",
]


def _duration_sec(wav_bytes: bytes) -> float:
    """Returns the duration of a WAV file based on its header, without decoding the data.

    Args:
        wav_bytes: The contents of the WAV file.

    Returns:
        Duration in seconds.
    """
    decoder = AudioDecoder(io.BytesIO(wav_bytes))
    return decoder.metadata.duration_seconds_from_header


def _iter_zip_items(
    zip_path: Path,
    max_audio_seconds: Optional[float],
) -> Iterable[Dict[str, Any]]:
    """Iterates through wav/txt pairs inside the archive, discarding those that are too long.

    Args:
        zip_path: Path to the zip archive.
        max_audio_seconds: Duration limit; ``None`` - no limit.

    Yields:
        Dictionaries of the form ``{“audio”: {‘array’: np.ndarray, “sampling_rate”: int},
        “transcription”: str}``.
    """
    logger.info("Opening zip: %s", zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
        wav_files = [m for m in members if m.lower().endswith(".wav")]
        wav_files.sort()

        logger.info("Found %d wav files in %s", len(wav_files), zip_path)

        for wav_name in wav_files:
            base = os.path.splitext(wav_name)[0]
            txt_name = base + ".txt"
            if txt_name not in members:
                continue

            with zf.open(txt_name, "r") as f_txt:
                transcription = f_txt.read().decode("utf-8").strip()

            with zf.open(wav_name, "r") as f_wav:
                raw = f_wav.read()

            duration_sec = _duration_sec(raw)
            if max_audio_seconds is not None and duration_sec > max_audio_seconds:
                continue

            waveform, sr = sf.read(io.BytesIO(raw), dtype="float32")

            yield {
                "audio": {
                    "array": waveform,
                    "sampling_rate": sr,
                },
                "transcription": transcription,
            }


def to_mfcc(
    dataset: Dataset | DatasetDict,
    n_mfcc: int = 13,
    n_mels: int = 32,
    sr: int = 16000,
    n_fft: int = 400,
    hop_length: int = 160,
    batch_size: int = 64,
    device: Optional[str] = None,
) -> Dataset | DatasetDict:
    """Calculates MFCCs for the ``audio`` column and replaces it with ``input_values``.

    No normalization is applied: the streaming model is trained on “raw”
    MFCCs. The result is (T, n_mfcc), as in :class:`ZipAudioDataset`.

    Args:
        dataset: Dataset with an ``audio`` column (dict: array, sampling_rate).
        n_mfcc: Number of MFCC coefficients.
        n_mels: Number of Mel filters within the MelSpectrogram.
        sr: Sampling rate.
        n_fft: STFT window length.
        hop_length: STFT step size.
        batch_size: Batch size for ``dataset.map``.
        device: ``‘cuda’`` for acceleration; ``None`` — auto-detection.

    Returns:
        A dataset with an ``input_values`` column of shape (T, n_mfcc).
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(
        "PyTorch batched MFCC (n_mfcc=%d, n_mels=%d, device=%s, batch=%d)",
        n_mfcc, n_mels, device, batch_size,
    )

    mfcc_transform = T.MFCC(
        sample_rate=sr,
        n_mfcc=n_mfcc,
        melkwargs={
            "n_fft": n_fft,
            "win_length": n_fft,
            "hop_length": hop_length,
            "f_min": 0.0,
            "f_max": sr / 2,
            "n_mels": n_mels,
            "center": False,
            "normalized": False,
            "mel_scale": "slaney",
        },
    ).to(device)

    def _process_batched(batched):
        mfcc_list = []
        for audio in batched["audio"]:
            waveform = torch.from_numpy(
                np.array(audio["array"], dtype=np.float32)
            ).unsqueeze(0).to(device)  # (1, L)
            mfcc = mfcc_transform(waveform).squeeze(0)  # (n_mfcc, T)
            mfcc_list.append(mfcc.T.cpu().numpy())      # (T, n_mfcc)
        batched["input_values"] = mfcc_list
        return batched

    processed = dataset.map(
        _process_batched,
        batched=True,
        batch_size=batch_size,
        desc="PyTorch MFCC",
        remove_columns=["audio"],
    )

    logger.info("MFCC computation complete.")
    return processed


def tokenize_labels(
    tokenizer_path: str,
    dataset: Dataset | DatasetDict,
) -> Dataset | DatasetDict:
    """Encodes ``transcription`` into ``input_ids`` (pad -> -100).

    Args:
        tokenizer_path: Path to the character tokenizer.
        dataset: Dataset with a ``transcription`` column.

    Returns:
        Dataset with an added ``input_ids`` column.
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    logger.info(
        "Tokenizer loaded (vocab_size=%d, pad_id=%d)",
        len(tokenizer), tokenizer.pad_token_id,
    )

    def _tokenize_function(example):
        model_inputs = tokenizer(
            example["transcription"],
            return_tensors=None,
            add_special_tokens=False,
        )
        label_ids = np.array(model_inputs["input_ids"], dtype=np.int64)
        if tokenizer.pad_token_id is not None:
            label_ids[label_ids == tokenizer.pad_token_id] = -100
        example["input_ids"] = label_ids.tolist()
        return example

    tokenized = dataset.map(
        _tokenize_function,
        batched=False,
        desc="Tokenizing transcriptions",
    )
    logger.info("Tokenization complete")
    return tokenized


def save_parquet(
    dataset: Dataset | DatasetDict,
    save_path: str,
    save_name: str = "dataset",
) -> None:
    """Saves the dataset to Parquet files.

    ``DatasetDict`` is split into ``train/valid/test.parquet``
    (only for existing splits); a single ``Dataset`` is written
    to ``<save_name>.parquet``.

    Args:
        dataset: A dataset or a dictionary of splits.
        save_path: The directory to save to (created if necessary).
        save_name: The filename for a single dataset.
    """
    os.makedirs(save_path, exist_ok=True)

    if isinstance(dataset, DatasetDict):
        for split in ("train", "valid", "test"):
            if split in dataset:
                path = os.path.join(save_path, f"{split}.parquet")
                dataset[split].to_parquet(path)
                logger.info("%s saved in %s", split, path)
    else:
        path = os.path.join(save_path, f"{save_name}.parquet")
        dataset.to_parquet(path)
        logger.info("Dataset saved in %s", path)


def zip_to_parquet(
    zip_paths: Sequence[str | Path],
    save_root: str,
    tokenizer_path: str = "src/utils/tokenizer",
    output_name: str = "valid",
    sampling_rate: int = 16000,
    max_audio_seconds: Optional[float] = 6.0,
    chunk_size: int = 0,
    device: Optional[str] = None,
) -> List[str]:
    """Extracts Parquet files (MFCC + input_ids) from ZIP archives containing WAV and TXT files.

    Args:
        zip_paths: Archives to process (usually one ``part_*.zip``).
        save_root: Directory for Parquet files.
        tokenizer_path: Path to the character tokenizer.
        output_name: Base filename
        sampling_rate: Audio sampling rate.
        max_audio_seconds: Duration limit; ``None`` — no limit.
        chunk_size: Number of samples to write to a single file (0 — all in one).
        device: ``‘cuda’``/ ``‘cpu’`` for MFCC; ``None`` — auto-detect.

    Returns:
        A list of paths to the written Parquet files.
    """
    os.makedirs(save_root, exist_ok=True)
    features = Features({
        "audio": Audio(sampling_rate=sampling_rate),
        "transcription": Value("string"),
    })

    buffer: List[Dict[str, Any]] = []
    written: List[str] = []

    def _flush() -> None:
        dataset = Dataset.from_list(buffer, features=features)
        dataset = to_mfcc(dataset, sr=sampling_rate, device=device)
        dataset = tokenize_labels(tokenizer_path, dataset)

        filename = (
            f"{output_name}.parquet"
            if chunk_size <= 0
            else f"{output_name}_chunk{len(written)}.parquet"
        )
        path = os.path.join(save_root, filename)
        dataset.to_parquet(path)
        logger.info("%s recorded: %d examples", path, len(dataset))
        written.append(path)

    for zip_path in zip_paths:
        for example in _iter_zip_items(Path(zip_path), max_audio_seconds):
            buffer.append(example)
            if chunk_size > 0 and len(buffer) >= chunk_size:
                _flush()
                buffer = []

    if buffer:
        _flush()
    return written


def _numpy_to_wav_bytes(audio: np.ndarray, sampling_rate: int) -> bytes:
    """Encodes a NumPy array into a WAV (PCM_16) file in memory."""
    audio = np.asarray(audio)
    if audio.dtype != np.int16:
        audio = audio.astype(np.int16)
    buffer = io.BytesIO()
    sf.write(buffer, audio, sampling_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def pkl_to_parquet(
    input_dir: str,
    output_dir: str,
    sampling_rate: int = 16000,
    recursive: bool = False,
    overwrite: bool = True,
) -> None:
    """Converts Golos pkl files to Parquet with audio and transcription.

    Each pkl is a dictionary ``{sample_id: (audio_array, (text, ...))}``.
    Result: one ``<pkl_name>.parquet`` file per pkl, with columns
    ``audio`` (WAV bytes) and ``transcription``.

    Args:
        input_dir: Directory containing the pkl files.
        output_dir: Directory for the Parquet files (created automatically).
        sampling_rate: Audio sampling rate in the pkl files.
        recursive: Search for pkl files recursively.
        overwrite: Overwrite existing Parquet files.
    """
    features = Features({
        "audio": Audio(sampling_rate=sampling_rate),
        "transcription": Value("string"),
    })
    os.makedirs(output_dir, exist_ok=True)

    if recursive:
        pkl_files = [
            os.path.join(root, name)
            for root, _, files in os.walk(input_dir)
            for name in files
            if name.endswith(".pkl")
        ]
    else:
        pkl_files = [
            os.path.join(input_dir, name)
            for name in os.listdir(input_dir)
            if name.endswith(".pkl")
        ]

    for pkl_path in sorted(pkl_files):
        base_name = os.path.splitext(os.path.basename(pkl_path))[0]
        out_path = os.path.join(output_dir, f"{base_name}.parquet")
        if os.path.exists(out_path) and not overwrite:
            logger.info("Skipped (already have): %s", out_path)
            continue

        with open(pkl_path, "rb") as f:
            obj = pickle.load(f)
        logger.info("Processing pkl: %s", pkl_path)

        if not isinstance(obj, dict):
            raise TypeError(f"{pkl_path}: expected dict, received {type(obj)}")

        rows = []
        skipped = 0
        for sample_id, value in obj.items():
            try:
                audio = value[0]
                transcription = value[1][0]
            except (IndexError, TypeError, KeyError):
                skipped += 1
                continue

            if not isinstance(audio, np.ndarray) or audio.ndim != 1 or len(audio) == 0:
                skipped += 1
                continue

            rows.append({
                "audio": {
                    "bytes": _numpy_to_wav_bytes(audio, sampling_rate),
                    "path": f"{sample_id}.wav",
                },
                "transcription": str(transcription),
            })

        if skipped:
            logger.warning("%s: records missed %d", pkl_path, skipped)
        if not rows:
            logger.warning("%s: no valid records; the file was not created", pkl_path)
            continue

        Dataset.from_list(rows, features=features).to_parquet(out_path)
        logger.info("Записан %s: %d примеров", out_path, len(rows))


def _build_parser() -> argparse.ArgumentParser:
    """Builds a CLI with the ``zip`` and ``pkl`` subcommands."""
    parser = argparse.ArgumentParser(
        description="Preparing Parquet datasets for ASR.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    zip_parser = subparsers.add_parser(
        "zip", help="zip with wav/txt -> parquet с MFCC and input_ids",
    )
    zip_parser.add_argument("--zip", dest="zip_paths", nargs="+", required=True,
                            help="Path to part_*.zip")
    zip_parser.add_argument("--out", required=True, help="Catalog for parquet")
    zip_parser.add_argument("--name", default="valid", help="Base filename")
    zip_parser.add_argument("--tokenizer", default="src/utils/tokenizer")
    zip_parser.add_argument("--max-audio-seconds", type=float, default=6.0)
    zip_parser.add_argument("--chunk-size", type=int, default=0)
    zip_parser.add_argument("--device", default=None)

    pkl_parser = subparsers.add_parser(
        "pkl", help="pkl Golos -> parquet with audio and transcript",
    )
    pkl_parser.add_argument("--input", required=True, help="Catalog with pkl")
    pkl_parser.add_argument("--out", required=True, help="Catalog for parquet")
    pkl_parser.add_argument("--recursive", action="store_true")
    pkl_parser.add_argument("--no-overwrite", action="store_true")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    if args.command == "zip":
        zip_to_parquet(
            zip_paths=args.zip_paths,
            save_root=args.out,
            tokenizer_path=args.tokenizer,
            output_name=args.name,
            max_audio_seconds=args.max_audio_seconds,
            chunk_size=args.chunk_size,
            device=args.device,
        )
    else:
        pkl_to_parquet(
            input_dir=args.input,
            output_dir=args.out,
            recursive=args.recursive,
            overwrite=not args.no_overwrite,
        )


if __name__ == "__main__":
    main()
