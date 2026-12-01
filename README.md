# Nationality and Region Prediction from Names: evaluation code

This repository contains the code, label decisions, and aggregate results for the comparison of six neural models and two LLMs on 135 UN member states. It contains no name lists or raw model outputs. The splits can be rebuilt from the public NaNa dataset (https://github.com/Kyubyong/name2nat). Check the licence of that dataset before use.

## Contents
| Folder | Content |
|---|---|
| `data/` | `build_dataset.py`, label decisions, counts per state, checksums of the 135-state splits |
| `e5_data/` | script and checksums for the 93-state splits |
| `llm/` | prompts, parser, GPT-4.1-mini Batch script, Qwen3-32B vLLM script, and Qwen3-32B model revision (135 states) |
| `llm_e5/` | prompts and parser for the 93-state list |
| `neural/` | training scripts (see below) |
| `analysis/` | main analysis, JSON-object parsing, 93-state analysis |
| `results/` | aggregate results reported in the paper |
| `checks/` | package lists of the two CUDA environments |

## Rebuild the data
```
python data/build_dataset.py --raw <NaNa folder> --out v1
(cd v1 && shasum -a 256 -c ../data/SPLIT_SHA256SUMS)
python e5_data/build_e5_data.py v1 v1_93
(cd v1_93 && shasum -a 256 -c ../e5_data/SPLIT_SHA256SUMS)
```
Both checks must report OK for all splits.

## Run the models
The training, LLM, and main analysis scripts use `<run folder>/code`, `<run folder>/data`, and `<run folder>/results`. Make one run folder for 135 states and one for 93 states. Put the scripts, the matching `prompts.py`, and the matching splits in each folder. Also create `logs/`, and create `ckpt/` for the scripts with checkpoints. Before running `run_vllm.py`, place `model_revision.txt` in the run folder.

- `train_neural_mac_10epoch.py`: the four light models on 135 states, and the ten-epoch CANINE and XLM-RoBERTa results in the supplement.
- `train_neural_mac_e5.py`: the four light models on 93 states. Use `--models svm fasttext cnn bilstm`.
- `train_neural_cuda.py`: the main CANINE and XLM-RoBERTa results on both data versions. Use `--models xlmr canine`. It requires a CUDA GPU. Set `NDI_CKPT` to a separate file for each process that runs at the same time.
- The reported CNN runs used Apple MPS, and the reported BiLSTM runs used the CPU. The Mac runs used Python 3.11.3, PyTorch 2.6.0, Transformers 4.57.6, scikit-learn 1.7.2, fasttext-wheel 0.9.2, and NumPy 1.26.4.
- `run_openai_batch.py` reads the key from the `OPENAI_API_KEY` environment variable. It sends names to the OpenAI API and costs money. Set `--budget` before use. The model version gpt-4.1-mini-2025-04-14 is scheduled to be shut down on 14 January 2027. Before the 93-state run, replace `prompts.py` with the file from `llm_e5/`.
- `run_vllm.py` runs Qwen3-32B. For 93 states, use `--methods zero` and the `prompts.py` from `llm_e5/`.

The only change to the GPT script for release is the way it reads the API key. The other model and analysis scripts are exact copies, and some were renamed. `build_e5_data.py` was written for release. Its output was checked against the 93-state files used in the study and matches them exactly. New GPU runs or LLM samples may differ from the reported results.

## Analysis
```
python analyze.py --split test_natural --folders gpt=<folder> qwen=<folder> --out <file>
python reparse_objects.py --src <folder> --dst <new folder>
python analyze_e5.py --full <135-state run folder> --e5 <93-state run folder> --llm gpt=<f135>,<f93> qwen=<f135>,<f93> --out <file>
```
Run `analyze.py` again with `--split test_balanced`. Keep `analyze.py` and `prompts.py` in the same folder as `reparse_objects.py` or `analyze_e5.py`. Each analysis script has a `--selftest` option that uses invented examples. `analyze.py` and `reparse_objects.py` need the rebuilt training split even for this test because `prompts.py` loads it.

## Responsible use
The labels are country labels from a Wikipedia-derived dataset. They do not establish legal nationality, ethnicity, or place of birth. Do not use the predictions for decisions about individuals.

## Licence
No licence has been specified yet.
