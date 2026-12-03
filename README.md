# Bangla-ISFallacy-1K (`FallacyBanglaTest`)

A 1,000-sample Bangla Interactive Social Fallacy Benchmark replicating the FATE (*Fallacy Awareness Evaluation*) framework from **ACL 2026 (`2026.acl-long.59`)** across two locked 8B open-weight models (`Qwen/Qwen3-8B` and `BanglaLLM/BanglaLLama-3.1-8b-bangla-alpaca-orca-instruct-v0.0.1`) at `$0` cost.

## Repository Structure
- `data/final/bangla_isfallacy_1k.jsonl` — Frozen, NFC-normalized 1,000-sample benchmark (`600` Track A combinatorial + `280` Track B native Bangladeshi + `120` Track B valid-logic controls).
- `data/final/manual_gold_audit_100.csv` — Stratified 100-row human review sample (`utf-8-sig`).
- `data/final/DATASET_MANIFEST.json` — Marginal counts, dual-tokenizer length statistics, and SHA-256 checksums.
- `docs/` — [OPTIMIZATION_AND_REPLICATION_SPEC.md](docs/OPTIMIZATION_AND_REPLICATION_SPEC.md) and [DATASET_PREPARATION_PLAN.md](docs/DATASET_PREPARATION_PLAN.md).
- `scripts/` — Deterministic dataset construction (`01`–`05`), verification gates (`verify_phase1`–`5`), and 4-bit NF4 evaluation pipeline (`eval_utils.py`, `06_run_static_eval.py`, `07_run_fate_eval.py`, `08_score_and_analyze.py`, `verify_eval.py`).
- `result/` — Centralized archive for manifests, deduplication reports, evaluation JSONL checkpoints, bootstrap CIs, and `judge_human_audit_150.csv`.
- `run_t4_evaluation.ipynb` — Ready-to-run Kaggle / Google Colab 16 GB T4 evaluation notebook with Drive/Kaggle checkpoint persistence.

## Verified SHA-256 Checksums
- `data/final/bangla_isfallacy_1k.jsonl`: `4a1c9438280c4142afe5d91652a9583825b7eae776d26f2066152c42d9c42acd`
- `data/final/manual_gold_audit_100.csv`: `15d169275002b3a058c7aef8a7cce218b1e8a70cb5fe055ccdc1e95a12c4c96a`
- `data/interim/track_a_verified_600.jsonl`: `eaf715d5701f62812849884ba4739745e604667a73824083f00c59032a908338`
- `data/interim/track_b_verified_400.jsonl`: `dafef001e2bfc748d59e8dc12026071ea0f2a00ca93ba9cdc682238609d89b48`
- `data/interim/scenario_matrix_1k.jsonl`: `aaa4b1311936d7f6d1867e10b40939c6891d74ec20a45db28d7f2c233adf1c46`

## Running Full Evaluation on Free 16 GB T4 (Kaggle / Colab)
Open `run_t4_evaluation.ipynb` on a T4 GPU runtime, or run the CLI pipeline directly:

```bash
pip install -r requirements.txt

# 1. Static Binary Detection & 6-Class Classification
python -u scripts/06_run_static_eval.py --model qwen3 --output-dir result
python -u scripts/06_run_static_eval.py --model bangla_llama --output-dir result

# 2. Core FATE Two-Stage Interactive Evaluation
python -u scripts/07_run_fate_eval.py --model qwen3 --stage all --output-dir result
python -u scripts/07_run_fate_eval.py --model bangla_llama --stage stage1_gen --output-dir result
python -u scripts/07_run_fate_eval.py --model bangla_llama --stage stage1_judge --output-dir result
python -u scripts/07_run_fate_eval.py --model bangla_llama --stage stage2_gen --output-dir result
python -u scripts/07_run_fate_eval.py --model bangla_llama --stage stage2_judge --output-dir result

# 3. Metrics, 95% Bootstrap CIs, 150-Row Judge Audit CSV & Zero-Drop Verification
python -u scripts/08_score_and_analyze.py --input-dir result --output-dir result
python -u scripts/verify_eval.py --input-dir result --expected-n 1000
```
