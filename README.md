# UzScriptBench

Script-shift robustness of LLMs for Uzbek: Cyrillic (CYR), Latin 1995 (LAT) and the 2026 Latin alphabet (LAT26, Law ÖRQ-1184, in force 22 April 2027).

Author: N.N. Abdullayev, Tashkent University of Humanities, Samarkand Campus (ORCID 0009-0001-8320-699X)

## Contents
- `code/uztranslit.py` – rule-based three-way transliterator (CYR / LAT / LAT26) and mixed-script generator. Tests: `python code/test_uztranslit.py` (96/96 checks).
- `code/stage1.py` – stage 1: SIB-200 (204) + Belebele (300), 4 conditions, 4 models (float16) + 9 tokenizers. Run in Colab/Kaggle with a GPU.
- `code/stage2.py` – stage 2: Qwen2.5-7B-Instruct and Qwen3-8B (4-bit NF4), SIB-200 (204) + Belebele (900). Run after `stage1.py` in the same Python session.
- `results/accuracy_ci.csv`, `results/accuracy_ci_stage2.csv` – accuracy, drop vs LAT (pp) and 95% paired bootstrap CI.
- `results/fertility.csv` – tokens per word by tokenizer and script.
- The 200-sentence review sample is the first 200 SIB-200 test sentences rendered with `uztranslit.py`.
- `code/make_figures.py` – recreates Figure 1 (fertility) and Figure 2 (accuracy drop) from the CSV files.

## Key results (16 Dec 2026)
- Round-trip transliteration over 72,629 words: 99.89% exact via LAT26, 99.28% via CYR.
- Cyrillic raises tokens per word by 23–152% on 7 of 8 tokenizers; LAT26 changes it by −3.7% to +3.3%.
- 1.5–3.8B models: no significant accuracy change. 7–8B models on Belebele: LAT26 −4.1 / −4.6 pp, CYR −5.2 / −3.1 pp (all 95% CIs above zero).

## Hardware
Google Colab, one NVIDIA T4 (16 GB). Data: SIB-200 and Belebele (uzn_Latn) from the Hugging Face Hub, under their original licences.
