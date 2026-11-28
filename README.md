# Speech Recognition with xLSTM

Streaming Russian ASR built on xLSTM + CTC: MFCC-13 without normalization,
a 3-stage curriculum pretraining on the RuYouTube corpus, and WER/CER
evaluation with optional KenLM decoding.

## Features

- **Model**: hidden size 768, 12 blocks (sLSTM in block 1, mLSTM in the
  rest), 4 heads, context length 2048 frames (20.5 s at hop 160 / 16 kHz),
  ~44.66M parameters;
- **CTC** with a blank token; character-level tokenizer (40 tokens:
  `<pad>, <unk>, <blank>, |, -, а-я, ё, <s>, </s>`);
- **Streaming training**: zip shards are read on the fly, MFCC features are
  computed in the data loader (no precomputed train features);
- **3-stage curriculum**: max audio length 7 → 12 → 20 s, loss-based
  filtering from a scan index, MFCC noise (alpha);
- **Evaluation on precomputed MFCC parquet**: WER + CER with greedy /
  beam / beam+KenLM (pyctcdecode) decoding;
- **Loss scan**: run the corpus or a validation set through the model and
  write a CSV loss index (for filtering and data cleaning);
- Hydra configs, bf16, multi-GPU (DDP), TensorBoard.

> Weights and checkpoints are not included in this repository: training
> starts from scratch (`checkpoint_dir: null` by default). Below is how to
> train, evaluate and build the loss indexes yourself.

## Repository layout

```
conf/
  config.yaml                  # run_mode, lm_decoder, scan, checkpoint_dir
  datasets/pretrain/sova.yaml  # zip shards, eval parquet, tokenizer, MFCC params
  curriculum/pretrain/         # stage1..3 and scan (loss-scan profile)
  models/xlstm_asr.yaml        # model architecture
  trainer/hf_trainer.yaml      # TrainingArguments + data collator
src/
  main.py                      # pretraining (zip corpus)
  main_loss_scan.py            # loss scan
  main_eval.py                 # checkpoint evaluation
  utils/pipeline_setup.py      # shared pipeline setup (tokenizer/model/LM/trainer)
  data/datasets.py             # ZipAudioDataset, parquet eval, loss index
  data/collators.py            # DataCollatorASRWithPadding
  data/preprocessing.py        # offline zip/pkl -> parquet (zip_to_parquet, to_mfcc)
  model/model.py               # ASRxLSTM (xLSTM stack + CTC head)
  trainer.py                   # TrainerxLSTM (CTC, alpha noise, scan)
  utils/metrics.py             # WER/CER, KenLmDecoder
```

## Installation

```bash
git clone https://github.com/Ar1stok/sr_xlstm.git
cd sr_xlstm
conda env create -n sr_xlstm -f environment_sr_xlstm.yaml
conda activate sr_xlstm
```

Environment notes:
- the sLSTM kernel is compiled JIT (ninja + nvcc, the CUDA toolkit from the
  environment is required);
- `load_dataset("parquet")` copies parquet files into the Hugging Face cache;
  if `$HOME` is small, point `HF_HOME` / `HF_DATASETS_CACHE` to a larger disk;
- on clusters without GRES, GPUs are not reserved by SLURM (launch without
  `--gres`).

## Data

- **Train**: zip shards `part_{0..35}.zip` of the RuYouTube corpus
  (path is set in `conf/datasets/pretrain/sova.yaml`; `part_37` is the eval
  corpus);
- **Eval**: parquet files with precomputed MFCC features:
  `ruyoutube_data/eval_part_mfcc/{valid_small,valid,valid_all,valid_all_clean}.parquet`
  (prepared offline with `src/data/preprocessing.py`);
- **Loss index**: `src/utils/loss_results.csv` — produced by the loss scan
  (stages 2/3 filter the corpus using it);
- **Tokenizer**: `src/utils/tokenizer/` (included in the repository);
- **KenLM** (for `beam_lm`): place `language_model/ru_3gram.bin` and
  `unigrams.txt` locally (not stored in git).

## Pretraining

```bash
# stage 1 (max 7 s)
python src/main.py curriculum=pretrain/stage1
# stage 2 (max 12 s) - from the best stage 1 checkpoint
python src/main.py curriculum=pretrain/stage2 \
    checkpoint_dir=<path-to-checkpoint>
# stage 3 (max 20 s)
python src/main.py curriculum=pretrain/stage3 \
    checkpoint_dir=<path-to-checkpoint>
# full resume (weights + optimizer + step)
python src/main.py curriculum=pretrain/stage3 \
    resume_from_checkpoint=<path-to-checkpoint>
```

Curriculum stages (`conf/curriculum/pretrain/`):

| Stage | Max audio, s | Steps | LR | Batch (per-device × accum) | Eval set |
|---|---|---|---|---|---|
| stage1 | 7 | 30,000 | 3e-4 | 64 × 8 | valid_small |
| stage2 | 12 | 36,000 | 7e-5 | 32 × 16 | valid |
| stage3 | 20 | 30,000 | 2e-5 | 16 × 32 | valid_all_clean |

Outputs go to `outputs/<date>/<time>/` (config, checkpoints, TensorBoard,
`eval_metrics.json`).

## Evaluation

```bash
# greedy
python src/main_eval.py run_mode=eval curriculum=pretrain/stage3 \
    checkpoint_dir=<path-to-checkpoint>
# beam + KenLM
python src/main_eval.py run_mode=eval curriculum=pretrain/stage3 \
    checkpoint_dir=<path-to-checkpoint> \
    lm_decoder.enabled=true lm_decoder.num_processes=12
# quick evaluation on a random subset
python src/main_eval.py run_mode=eval curriculum=pretrain/stage3 \
    checkpoint_dir=<path-to-checkpoint> \
    datasets.eval.sample=5000 datasets.eval.sample_seed=42
```

## Loss scan

```bash
# scan the training corpus (to build a loss filter for the next stage)
python src/main_loss_scan.py run_mode=loss_scan curriculum=pretrain/scan \
    checkpoint_dir=<path-to-checkpoint> scan.output=./losses/stage4.csv
# scan a validation set (to find broken examples)
python src/main_loss_scan.py run_mode=loss_scan curriculum=pretrain/scan \
    checkpoint_dir=<path-to-checkpoint> scan.dataset=eval \
    scan.parquet_file=valid_all.parquet scan.output=./losses/eval_valid_all.csv
```

## License / TODO

The model is built on [NX-AI/xLSTM](https://github.com/NX-AI/xlstm).
