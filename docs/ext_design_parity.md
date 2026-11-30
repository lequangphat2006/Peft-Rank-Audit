# EXT-1 — Design parity table for XLM-R and PhoBERT

Purpose: to show reviewers exactly what is held the same (for a fair comparison) and what **cannot** be the same (confounders of the two-model comparison). Fill the "Verification" column with the preflight results / logs when running.

## A. Held identical
| Component | XLM-R (R1) | PhoBERT (B1X) | Verification |
|---|---|---|---|
| Method | LoRA, α = 2r | LoRA, α = 2r | `alpha_mode` column |
| Target modules | same module groups (Q, K, V, O, FFN) via `rankcap.py` | same as XLM-R | run_pilot log |
| Number of layers | 12 | 12 | model config |
| Rank | 1, 4, 8, 16, 32 | 1, 4, 8, 16, 32 | `ext_merge.py` |
| Epochs | 6 (main) | 6 | `epochs` column |
| Batch, max_len | 32, 128 | 32, 128 | `batch_size`, `max_len` columns |
| Precision | fp16 | fp16 | `precision` column |
| Data split | train / calibration / test | same | `ext_preflight.py` item [3] |
| Test labels | — | identical line by line to XLM-R | `ext_preflight.py` item [4] |
| LR procedure | grid of 4 LRs + one-step extension; 3 tuning seeds 400–402; tie 0.005 | identical | `ext_lr_rule.py` |
| LR scoring | Macro-F1 on calibration | same | `--eval_file calibration.csv` |
| Metrics | Macro-F1, NLL, neutral F1, ECE after temperature scaling | same | `ext_*` scripts |
| Number of main-run seeds | 16 (200–215) | 16 (300–315) | `ext_merge.py` |
| Software | peft 0.21.2, transformers 5.16.1 | same | `ext_preflight.py` item [6] |

## B. CANNOT be made identical (confounders, must be stated in the paper)
| Factor | XLM-R | PhoBERT |
|---|---|---|
| Tokenizer | SentencePiece (multilingual) | Vietnamese BPE (needs word-segmented text) |
| Word segmentation | no | yes (Vietnamese word segmentation tool) |
| Pre-training data | CC-100 multilingual | Vietnamese corpus of ~20 GB |
| Vocabulary | ~250 thousand | ~64 thousand |
| Parameters | ~278 million (mostly embeddings) | ~135 million |
| Token sequence length for the same sentence | differs | differs (the fraction truncated at max_len 128 must be reported: `ext_preflight.py --tok_stats`) |
| Seeds | 200–215 | 300–315 (seed numbers have no shared meaning across the two models) |

## C. Interpretation notes
Because A and B both change when the model changes, the model × rank interaction effect (E1) only tells us that **the two models, as configured here, respond to rank differently**; it does not permit attributing the difference to the tokenizer, word segmentation, size, or pre-training data. Say "model-dependent", not "proved architecture-dependent".
