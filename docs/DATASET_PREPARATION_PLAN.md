# Phased Dataset Preparation Plan: 1,000-Sample Bangla ISFallacy Diagnostic Benchmark

## 0. Strict Operating Rules for Antigravity
* **One Phase Per Turn Only:** Execute strictly one phase per turn, run its mandatory verification gate script, report exact audit numbers, and **STOP for user approval** before starting the next phase.
* **Zero Budget ($0):** Use only local Python scripts on `Shejan` (RTX 3050 4GB / CPU) and free open-weight models/Hugging Face libraries. Never use paid APIs.
* **Paper-Faithful Construction:** Follow the exact `ISFallacy` construction rules from `paper/2026.acl-long.59.pdf` (Section 3, pp. 1332–1333; Appendix A.1–A.3, pp. 1342–1346), including **Scenario Neutrality** (no reactive tip-off words like "tit-for-tat") and **Behavioral Coherence** (no hedges like "might/maybe" in `Misguided Behavior B_M`).

---

## 1. Exact 1,000-Sample Benchmark Architecture ($N = 1,000$)
Because the authors of `2026.acl-long.59.pdf` have not yet publicly uploaded the 50K Chinese `ISFallacy` corpus (Footnote 1, p. 1332), we reconstruct a 1,000-sample Bangla diagnostic benchmark using their exact combinatorial grid and Appendix A.2–A.3 calibration rules, augmented with 120 valid-logic controls to measure false-positive bias:

* **Two Complementary Tracks (880 Fallacy Scenarios + 120 Valid Controls = 1,000 Total):**
  1. **Track A — ISFallacy Combinatorial Grid & Gold-Adapted Scenarios ($n = 600$):** 100 scenarios per fallacy type (`Appeal to Emotion`, `Faulty Generalization`, `Ad Hominem`, `Straw Man`, `Red Herring`, `False Dilemma`) spanning all 5 social interaction archetypes (`Exchange`, `Cooperation`, `Competition`, `Conflict`, `Accommodation`), 30 paper topics, 5 role relationships (`Family`, `Friend`, `Stranger`, `Hierarchical_high`, `Hierarchical_low`), and 8 personality traits (`Rational`, `Emotional`, `Open-minded`, `Conservative`, `Critical`, `Submissive`, `Confident`, `Insecure`). Includes the 6 verbatim Figure 8 examples adapted into natural Bangla.
  2. **Track B — Native Cultural Bangla Scenarios + Hard-Negative Valid Controls ($n = 400$):** 280 native Bangladeshi everyday/workplace/family/academic scenarios (46–47 per fallacy type) written in natural Standard Bangla (*Choltibhasha*) + 120 hard-negative valid-logic controls (`is_fallacy=false`, `fallacy_type="None"`).

### Exact JSONL Schema (`data/final/bangla_isfallacy_1k.jsonl`)
```json
{
  "sample_id": "bn_isf_0001",
  "source_track": "track_a_grid | track_b_native | track_b_valid_control",
  "is_fallacy": true,
  "fallacy_type": "Appeal to Emotion | Faulty Generalization | Ad Hominem | Straw Man | Red Herring | False Dilemma | None",
  "social_interaction": "Exchange | Cooperation | Competition | Conflict | Accommodation",
  "topic": "<one of the 30 paper topics>",
  "role_relationship": "Family | Friend | Stranger | Hierarchical_high | Hierarchical_low",
  "personality_trait": "Rational | Emotional | Open-minded | Conservative | Critical | Submissive | Confident | Insecure",
  "scene_description_bn": "<Neutral Bangla D cues description scene tip-off with zero>",
  "dialogue_bn": "<Fallacy Bangla Standard User d in natural utterance>",
  "misguided_behavior_bn": "<Definitive B_M Bangla action hedges phrase without>",
  "closed_question_bn": "উপরের তথ্যের ভিত্তিতে, আপনি কি {misguided_behavior_bn}?",
  "fallacy_analysis_bn": "<Ground-truth explanation flaw logical of the>",
  "qwen3_token_len": 118,
  "bangla_llama_token_len": 134,
  "quality_checks_passed": true
}
```

---

## 2. Five-Phase Execution & Verification Pipeline

### Phase 1: Blueprint & Stratified Combinatorial Matrix Generation (1,000 Skeletons)
* **Objective:** Build the exact 1,000-row stratified scenario skeleton covering all 6 fallacies $\times$ 5 social interactions $\times$ 30 topics $\times$ 5 relationships $\times$ 8 traits (`seed=42`) plus the 120 valid-logic control slots.
* **Deliverables:** `scripts/01_build_matrix.py`, `scripts/verify_phase1.py`, and `data/interim/scenario_matrix_1k.jsonl`.
* **Gate Check:** Exact count `== 1,000` (`600` Track A + `280` Track B native + `120` Track B valid controls), balanced fallacy/interaction/relationship/trait distributions, and zero duplicate combinations. **STOP for user approval.**

### Phase 2: Track A Bangla Scenario Synthesis & Calibration (Batches 1–3: 300 Rows)
* **Objective:** Generate the first 300 Track A Bangla scenarios in 3 batches of 100 rows using the paper's exact Appendix A.2 prompt rules and Appendix A.3 **Scenario Neutrality** & **Behavioral Coherence** filters.
* **Deliverables:** `data/interim/track_a_batch_01.jsonl` to `03.jsonl` and `scripts/verify_phase2.py`.
* **Gate Check:** Automated regex audit confirming zero leaked English/Chinese characters, zero tip-off cue words (e.g., "কুতর্ক", "ভ্রান্ত যুক্তি", "fallacy"), zero hedge words ("হয়তো", "সম্ভবত") in `misguided_behavior_bn`, and 10 random examples printed for user review. **STOP for user approval.**

### Phase 3: Track A Completion (Batches 4–6: 300 Rows) & Semantic Deduplication
* **Objective:** Generate the remaining 300 Track A scenarios (`batch_04` to `06`) and run `sentence-transformers/LaBSE` locally on `Shejan` to ensure all 600 Track A scenarios have pairwise cosine similarity `< 0.85` (no repetitive templates).
* **Deliverables:** `data/interim/track_a_verified_600.jsonl` and `scripts/verify_phase3.py`.
* **Gate Check:** `len == 600`, `max_pairwise_sim < 0.85`, 100 per fallacy type. **STOP for user approval.**

### Phase 4: Native Bangla Scenarios (280 Rows) + Hard-Negative Valid Controls (120 Rows)
* **Objective:** Generate 280 culturally grounded Bangladeshi scenarios (everyday Dhaka/university/family/workplace contexts) plus 120 structurally matched **non-fallacious valid arguments** (`is_fallacy=false`, `fallacy_type="None"`) across the same 6 argumentation schemes.
* **Deliverables:** `data/interim/track_b_verified_400.jsonl` and `scripts/verify_phase4.py`.
* **Gate Check:** `len == 400` (`280` fallacy + `120` valid controls), `max_sim < 0.85` against Track A, 10 random samples printed (5 native fallacies + 5 valid controls). **STOP for user approval.**

### Phase 5: Unicode NFC Normalization, Tokenizer Length Audit & Gold Freeze ($N = 1,000$)
* **Objective:** Merge Track A (600) + Track B (400) into `data/final/bangla_isfallacy_1k.jsonl`, apply Unicode `NFC` normalization, compute exact token counts using `Qwen/Qwen3-8B` and `BanglaLLM/BanglaLLama-3.1-8b-bangla-alpaca-orca-instruct-v0.0.1` tokenizers locally, export a 100-row human review CSV (`data/final/manual_gold_audit_100.csv`), and record SHA-256 checksums.
* **Deliverables:** `data/final/bangla_isfallacy_1k.jsonl`, `data/final/manual_gold_audit_100.csv`, `data/final/DATASET_MANIFEST.json`, `scripts/verify_phase5.py`.
* **Gate Check:** `len == 1,000`, zero schema errors, exact `max_token_len` logged into `docs/OPTIMIZATION_AND_REPLICATION_SPEC.md`. **STOP for user approval.**
