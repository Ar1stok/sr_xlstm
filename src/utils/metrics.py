"""WER/CER metric computation for CTC ASR evaluation."""
import logging
import multiprocessing as mp
import os

import numpy as np
import pyctcdecode
import torch
from jiwer import cer, wer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class KenLmDecoder:
    """Beam-search CTC decoder with KenLM (pyctcdecode) on top of char-CTC.

    The model outputs logits ``(T, num_classes)`` in the Wav2Vec2 layout:
    ``<pad>=0, <unk>=1, <blank>=2, |=3, characters 4..``. pyctcdecode expects
    an alphabet consisting of the emitted characters (excluding blank) and adds blank to the end itself,
    while ``|`` is automatically replaced with a space (the word boundary for KenLM).
    Therefore, we treat the character columns (indices >= 3) as the alphabet, and place the blank column
    (index 2) last.

    Args:
        tokenizer: Wav2Vec2CTCTokenizer with vocab.json (blank_id=2).
        kenlm_model_path: Path to the KenLM binary model (n-gram).
        unigrams_path: Path to the unigram vocabulary file (one line per word).
        alpha: LM weight in shallow fusion.
        beta: Length normalization weight.
    """

    def __init__(self, tokenizer, kenlm_model_path=None, unigrams_path=None,
                 alpha=0.5, beta=1.0, num_processes=1, beam_width=100):

        vocab = tokenizer.get_vocab()
        self._blank_id = tokenizer.convert_tokens_to_ids("<blank>")
        # Issued tokens - everything except special tokens. We also exclude <s>/</s>:
        # These are boundary markers; the greedy decoder skips them (skip_special_tokens).
        special = {"<pad>", "<unk>", "<blank>", "<s>", "</s>"}
        self._char_ids = sorted(i for t, i in vocab.items() if t not in special)
        self._labels = [t for t, i in sorted(vocab.items(), key=lambda kv: kv[1])
                        if t not in special]

        unigrams = None
        if kenlm_model_path and unigrams_path and os.path.isfile(unigrams_path):
            with open(unigrams_path, encoding="utf-8") as handle:
                unigrams = [t.lower() for t in handle.read().strip().split("\n")]

        if kenlm_model_path:
            self._decoder = pyctcdecode.build_ctcdecoder(
                labels=self._labels,
                kenlm_model_path=kenlm_model_path,
                unigrams=unigrams,
                alpha=alpha,
                beta=beta,
            )
        else:
            # Beam search without LM.
            self._decoder = pyctcdecode.build_ctcdecoder(labels=self._labels)
        self._uses_lm = kenlm_model_path is not None
        self._num_processes = int(num_processes)
        self._beam_width = int(beam_width)

    def decode(self, logits: np.ndarray, lengths=None) -> list[str]:
        """Decodes a batch of logits ``(B, T, num_classes)`` into text."""
        logits = np.asarray(logits, dtype=np.float32)
        char_logits = logits[:, :, self._char_ids]
        pad_frames = np.all(~np.isfinite(char_logits), axis=-1)
        pad_frames &= ~np.isfinite(logits[:, :, self._blank_id])
        zero_frames = np.all(logits == 0, axis=-1)
        pad_frames |= zero_frames
        if pad_frames.any():
            logits[pad_frames] = -np.inf
            logits[pad_frames, self._blank_id] = 0.0

        if lengths is not None and len(lengths) != len(logits):
            logger.warning(
                "LM: len(lengths)=%d != len(logits)=%d — без обрезки",
                len(lengths), len(logits),
            )
            lengths = None

        pyc_logits_list = []
        for i, frame_logits in enumerate(logits):
            if lengths is not None:
                frame_logits = frame_logits[:int(lengths[i])]
            chars = frame_logits[:, self._char_ids]                     # (T, N_chars)
            blank = frame_logits[:, self._blank_id:self._blank_id + 1]  # (T, 1)
            pyc_logits_list.append(
                np.concatenate([chars, blank], axis=1)
            )                                                           # (T, N_chars+1)

        if self._num_processes > 1 and len(pyc_logits_list) > 1:
            with mp.Pool(self._num_processes) as pool:
                return self._decoder.decode_batch(
                    pool, pyc_logits_list, beam_width=self._beam_width
                )

        return [
            self._decoder.decode(x, beam_width=self._beam_width)
            for x in pyc_logits_list
        ]


def call_compute_metrics(tokenizer, blank_id: int = 2, lm_decoder=None,
                         input_lengths_getter=None):
    """Create a WER/CER function for HuggingFace Trainer.

    CTC decoding: beam search + KenLM (if ``lm_decoder`` is provided) or
    greedy argmax. Comparison with the reference using jiwer.

    Args:
        tokenizer: A tokenizer with decode() and pad_token_id.
        blank_id: The index of the blank token (for greedy decoding).
        lm_decoder: An instance of KenLmDecoder or None (greedy mode).

    Returns:
        compute_metrics(eval_pred) -> dict[str, float] with keys ``wer``
        and ``cer`` (CER per character, including spaces—as calculated by jiwer).
    """
    def compute_metrics(eval_pred) -> dict[str, float]:
        logits, labels = eval_pred
        logger.info("Logits shape: %s, labels shape: %s", logits.shape, labels.shape)

        if lm_decoder is not None:
            logger.info("Decoding beam search + KenLM...")
            lengths = (
                input_lengths_getter()
                if input_lengths_getter is not None else None
            )
            pred_texts = lm_decoder.decode(logits, lengths=lengths)
        else:
            logits_torch = torch.from_numpy(np.asarray(logits, dtype=np.float32))
            pred_ids = torch.argmax(logits_torch, dim=-1)  # [batch, time]
            pred_texts = []
            for path in pred_ids:
                collapsed = torch.unique_consecutive(path, dim=0)
                tokens = [t.item() for t in collapsed if t != blank_id]
                pred_texts.append(tokenizer.decode(tokens, skip_special_tokens=True))

        # Process references: replace -100 with pad_token_id, filter pads.
        labels[labels == -100] = tokenizer.pad_token_id
        ref_texts = []
        for label in labels:
            tokens = label[label != tokenizer.pad_token_id].tolist()
            ref_texts.append(tokenizer.decode(tokens, skip_special_tokens=True))

        # Compute WER and CER.
        wer_score = wer(ref_texts, pred_texts)
        cer_score = cer(ref_texts, pred_texts)
        logger.info("WER: %.4f | CER: %.4f (batch_size=%d)",
                    wer_score, cer_score, len(pred_texts))

        if pred_texts:
            for idx in range(min(3, len(pred_texts))):
                logger.info("Sample PRED: %s", pred_texts[idx])
                logger.info("Sample REF:  %s", ref_texts[idx])

        return {"wer": wer_score, "cer": cer_score}

    return compute_metrics
