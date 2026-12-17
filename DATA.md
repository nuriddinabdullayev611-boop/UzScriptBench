# UzScriptBench data card

## What the benchmark is
Every item of two human-translated Uzbek (Latin, `uzn_Latn`) test sets is rendered in several scripts by the
rule-based transliterator `code/uztranslit.py`. The gold label never changes, because only the script changes.

| Source | Split | Items | Options | Text per item | Licence |
|---|---|---|---|---|---|
| SIB-200 (`Davlan/sib200`, `uzn_Latn`) | test | 204 | 7 topic labels | 1 sentence | CC BY-SA 4.0 |
| Belebele (`facebook/belebele`, `uzn_Latn`) | test | 900 (488 unique passages) | 4 answers | passage + question + 4 answers | CC BY-SA 4.0 |

## Conditions
| Code | Content |
|---|---|
| LAT | source text, apostrophes in oʻ/gʻ unified to U+02BB, tutuq to U+02BC |
| CYR | LAT → Cyrillic (1940 standard) |
| LAT26 | LAT → 2026 Latin alphabet (Law O‘RQ-1184: oʻ→ö, gʻ→ğ, sh→ş, ch→ç) |
| MIXr_sk | each word switched with probability r (10–90%) to CYR or LAT26 (equal chance), random seed k |
| CYR2LAT, LAT26_2LAT, MIXr_sk_2LAT | the degraded text converted back to LAT (transliterate-then-prompt) |
| PERM_LAT, PERM_CYR | Belebele answer options cyclically shifted by one position (option-order control) |

Seeds are item- and field-specific (`seed = item id`, `item id × 10 + option`, `item id + 5000` for the question,
plus `1,000,003 × k` for seed k), so every variant is reproducible from the code alone. Instructions and option
letters stay in English in every condition; only the Uzbek content changes.

## Number of items in each analysis
| Analysis | Items |
|---|---|
| Accuracy, all conditions, all models | 204 SIB-200 + 900 Belebele = 1,104 |
| Option-order control | 900 Belebele |
| Tokenizer fertility | 204 SIB-200 sentences + 488 unique Belebele passages = 692 texts |
| Transliteration round trip | all words of the 1,104 items |

## Known limitations
- CYR and LAT26 text is machine-generated, not written natively in those scripts.
- Rule-based Cyrillic output is non-standard for some loanwords and names, and for t+s boundaries written ц.
- FLORES-200 sentences are public, so pre-training contamination of the LAT source cannot be excluded; the CYR
  and LAT26 renderings did not exist before this work.
