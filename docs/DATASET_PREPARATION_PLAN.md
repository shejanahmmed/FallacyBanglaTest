# Phased Dataset Preparation Plan: 1,000-Sample Bangla Fallacy Diagnostic Benchmark

## 0. Strict Operating Rules for Antigravity (Read First)
* **One Phase Per Turn Only:** You are strictly forbidden from executing multiple phases in a single run or jumping ahead. Complete the active phase, run its mandatory verification gate script, report the exact audit numbers, and **STOP for user approval** before starting the next phase.
* **Zero Budget ($0):** Use only free open-source tools (`pypdf`/`pdfplumber`, `pandas`, `scikit-learn`, `sentence-transformers/LaBSE`, free Hugging Face datasets, and local CPU/RTX 3050 4GB VRAM on `Shejan`). Never use paid translation or LLM APIs.
* **No Silent Drops or Guessing:** Every row must retain a deterministic `sample_id` mapped to the original Chinese source item (for translated items) or native source tag (for native items). Any rejected row must be logged in `data/logs/rejected_samples.jsonl` with an explicit rejection reason and replaced via stratified resampling.

---

## 1. Target Dataset Architecture ($N = 1,000$ Total)
To separate **true cross-lingual fallacy transfer** from **translation artifacts** and **false-positive over-flagging**, the final dataset (`data/final/bangla_fallacy_1k.jsonl`) must satisfy this exact composition:

| Split Track | Count | Purpose in Diagnostic Test |
| :--- | :---: | :--- |
| **Track A: Controlled Chinese $\rightarrow$ Bangla Translation** | **700** | Directly mirrors the source paper's 50K Chinese test distribution (stratified across all fallacy categories + non-fallacious controls) for apples-to-apples comparison. |
| **Track B: Native Bangla Argumentative Samples** | **300** | Authentic Standard Bangla (*Choltibhasha*) arguments and culturally grounded Bangla fallacies + hard valid-logic controls, proving the phenomenon is not a translation artifact. |
| **Total Final Dataset** | **1,000** | **100% schema-validated, Unicode-normalized, deduplicated, and audited.** |

### Required JSONL Schema (Every Row Must Match Exactly)
```json
{
  "sample_id": "bn_tr_0001",
  "source_track": "translated_zh | native_bn",
  "source_zh_id": "zh_orig_10492 | null",
  "source_zh_text": "<verbatim Chinese text or null>",
  "bangla_text": "<NFC-normalized Bangla Standard text>",
  "back_translated_en": "<English A Track back-translation for null or>",
  "labse_cosine_sim": 0.912,
  "is_fallacy": true,
  "fallacy_type": "<exact label from reference paper taxonomy or 'none'>",
  "hard_negative_closest_type": "<if is_fallacy=false, closest fallacy pattern; else null>",
  "char_len": 142,
  "qwen3_token_len": 58,
  "bangla_llama_token_len": 64,
  "audit_status": "verified_auto | verified_gold_manual"
}
```
