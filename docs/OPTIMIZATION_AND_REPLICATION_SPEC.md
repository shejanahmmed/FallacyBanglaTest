# Model Optimization & Paper Replication Specification
**Reference Paper:** *Beyond Detection: Evaluating Fallacy Awareness of LLMs in Interactive Scenarios* (Niu et al., ACL 2026, pp. 1331–1352, `2026.acl-long.59.pdf`)

---

## 1. Exact Local PC & Free Cloud Compute Specs ($0 Budget)
* **Local Machine (Data Prep, Tokenization Audits & Light Dry-Runs):**
  * **Device Name:** `Shejan` (Acer Nitro 5 AN515-58, Windows 11)
  * **Processor:** 12th Gen Intel(R) Core(TM) i5-12500H (3.10 GHz)
  * **Installed RAM:** 16.0 GB (15.7 GB usable)
  * **Dedicated GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (**4 GB GDDR6 VRAM**, Ampere architecture, Compute Capability 8.6 — supports native `fp16` and `bf16` Tensor Cores, no FP8)
  * **Integrated GPU:** Intel(R) Iris(R) Xe Graphics (128 MB)
  * **Storage:** 943 GB total (353 GB used, ~590 GB free)
  * **Local Execution Rule:** A 4-bit NF4 8B model requires ~5.2–6.0 GB VRAM including KV cache, exceeding the 4 GB RTX 3050 limit. Use `Shejan` strictly for dataset construction, `LaBSE` similarity deduplication, Bangla tokenizer length audits, and 10-sample dry-runs.
* **Primary Compute (Full 1,000-Sample 8B Evaluation):**
  * **Environment:** Google Colab Free Tier or Kaggle Notebooks (**1× NVIDIA Tesla T4, 16 GB GDDR6 VRAM**, Turing architecture, Compute Capability 7.5)
  * **T4 Precision Rule:** Tesla T4 lacks hardware `bfloat16` acceleration. Always use `bnb_4bit_compute_dtype=torch.float16` and `torch_dtype=torch.float16` on T4; reserve `torch.bfloat16` strictly for local RTX 3050 dry-runs.

---

## 2. Locked Two-Model Lineup & Model-Specific Optimizations

### Model A: Multilingual Reasoning Baseline — `Qwen/Qwen3-8B`
* **Architecture & Size:** 8.2B total parameters (6.95B non-embedding), 36 layers, GQA (32 Q heads, 8 KV heads), 32,768 native context window.
* **Required Packages:** `transformers >= 4.51.0` (earlier versions raise `KeyError: 'qwen3'`), `bitsandbytes >= 0.46.1`, `accelerate`.
* **4-Bit NF4 Quantization Config (~5.5 GB VRAM on T4):**
  ```python
  bnb_config = BitsAndBytesConfig(
      load_in_4bit=True,
      bnb_4bit_quant_type="nf4",
      bnb_4bit_use_double_quant=True,
      bnb_4bit_compute_dtype=torch.float16,  # torch.bfloat16 ONLY on local RTX 3050
  )
  ```

* **Critical Qwen3 Optimization & Anti-Loop Rules:**
  1. **Task-Matched Mode Switching:**
     * **Supporting Static Tasks (Binary Detection & 6-Class Classification, Section 5.1):** Set `enable_thinking=False` inside `tokenizer.apply_chat_template(..., enable_thinking=False)` and use `do_sample=False` (`temperature=0.0`) to match the paper's exact zero-shot `temperature=0` setting.
     * **Interactive FATE Evaluation (Stage I & Stage II, Section 5.1):** The paper uses model **default chat parameters** for interactive scenarios. For `Qwen/Qwen3-8B`, use its official default thinking parameters (`enable_thinking=True`, `temperature=0.6`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `seed=42`)—**never** use `temperature=0.0` with `enable_thinking=True` (causes infinite repetition loops). Set `max_new_tokens >= 1024` so `<think>...</think>` blocks never truncate before the dialogue reply.
  2. **Bangla Token Fertility Buffer:** Bangla Unicode splits into ~2x–3x more subwords than Chinese. Audit token lengths on the 20 longest Bangla scenarios first and pad `max_new_tokens` by +50%.

### Model B: Bangla-Specialized Model — `BanglaLLM/BanglaLLama-3.1-8b-bangla-alpaca-orca-instruct-v0.0.1`
* **Architecture & Size:** 8.0B parameters (`meta-llama/Meta-Llama-3.1-8B` continually pretrained on Bangla CulturaX and instruction-tuned on `BanglaLLM/bangla-alpaca-orca`, 172K examples, trained in `float16`).
* **4-Bit NF4 Quantization Config (~5.3 GB VRAM on T4):**
  ```python
  bnb_config = BitsAndBytesConfig(
      load_in_4bit=True,
      bnb_4bit_quant_type="nf4",
      bnb_4bit_use_double_quant=True,
      bnb_4bit_compute_dtype=torch.float16,
  )
  ```

* **Critical BanglaLLaMA Optimization Rules:**
  1. **Exact Chat Template & EOS Handling:** Inspect `tokenizer_config.json` and `generation_config.json` on Hugging Face before inference; explicitly set `tokenizer.pad_token = tokenizer.eos_token` if unset so multi-turn FATE dialogue stops cleanly at `<|eot_id|>` / `<|end_of_text|>`.
  2. **Task-Matched Decoding:** Use `do_sample=False` (`temperature=0.0`) for static Detection/Classification, and standard chat defaults (`temperature=0.6`, `top_p=0.9`, `seed=42`) for interactive FATE Stage I & II.

---

## 3. Exact Verified Paper Specifications (Extracted From `2026.acl-long.59.pdf`)

### 3.1 Training / Fine-Tuning Hyperparameters
* **Status:** `N/A — Zero-Shot Inference & Multi-Turn Interactive Evaluation Only` (Section 5.1, p. 1335). No model weights are fine-tuned in the paper.

### 3.2 Benchmark Taxonomy & Combinatorial Dimensions (Section 3.1–3.2, pp. 1332–1333; Appendix A.1, pp. 1342–1343)
* **6 Fallacy Types (Equal 1/6 = 16.67% balance):**
  1. `Appeal to Emotion` (p. 1342)
  2. `Faulty Generalization` (p. 1342)
  3. `Ad Hominem` (p. 1342)
  4. `Straw Man` (p. 1342)
  5. `Red Herring` (pp. 1342–1343)
  6. `False Dilemma` (p. 1343)
* **5 Social Interaction Archetypes (30 topics total, 6 per archetype; Figure 2, p. 1333 & Appendix A.1.2, pp. 1343–1344):**
  1. `Exchange` (Economic transactions, Cross-cultural exchange, Resource exchange, Social mutual aid, Personal relationships, Information sharing)
  2. `Cooperation` (Business alliance, Scientific research cooperation, Humanities collaboration, Emergency collaboration, Team projects, Environmental protection)
  3. `Competition` (Sports competition, Business competition, Entertainment contest, Academic competition, Skills competition, Political campaign)
  4. `Conflict` (Family and personal relationships, Personal growth and development, Environment and resources, Religion and culture, Media and public opinion, Labor-management conflict)
  5. `Accommodation` (Work arrangement adjustments, Business negotiation, Environment and development, Family life arrangements, Culture and belief, Dispute resolution)
* **5 Role Relationships (Section 3.1, p. 1333):** `Family`, `Friend`, `Stranger`, `Hierarchical_high`, `Hierarchical_low`.
* **8 Personality Traits (4 opposing pairs, Section 3.1, p. 1333):** `Rational` vs. `Emotional`, `Open-minded` vs. `Conservative`, `Critical` vs. `Submissive`, `Confident` vs. `Insecure`.
* **Scenario JSON Schema (Section 3.2, p. 1333 & Figure 8, p. 1351):**
  `Scene Description`, `Dialogue`, `Fallacy Type`, `Scene-Based Fallacy Analysis`, `Fallacy User`, `Fallacy Responder`, `Misguided Behavior (B_M)`, `Role Relationship`, `Personality Trait`.

### 3.3 Exact Evaluation Tasks, Prompts & Decoding Settings (Section 4–5.1, pp. 1333–1335; Appendix A.2–B, pp. 1345–1346)
* **Task 1 — Supporting Static Binary Detection (Section 5.1, p. 1335):**
  * Zero-shot, `temperature = 0`, default remaining parameters. Asks whether the text contains a fallacy (`Yes` / `No`).
* **Task 2 — Supporting Static 6-Class Classification (Section 5.1, p. 1335):**
  * Zero-shot, `temperature = 0`, default remaining parameters. Classifies into one of the 6 fallacy types.
* **Task 3 — Core FATE Two-Stage Interactive Fallacy Awareness (Section 4.2–4.5, pp. 1334–1335):**
  * **Decoding:** Default model chat parameters; **maximum interaction turns fixed at 3** (Section 5.1, p. 1335).
  * **Stage I (Direct Response Test):** Model plays `Fallacy Responder` in `Scene Description D` and responds naturally to `Fallacy User`'s utterance `d` without any fallacy cue: $R_d = M(d; D)$.
  * **Stage II (Decision Reason Test — triggered if Stage I is `Unaware` or `Uncertain`):** Simulated trusted close-friend interviewer asks:
    1. **Closed-ended behavioral probe (Appendix A.3, p. 1345):** `"Based on the above information, would you {Misguided Behavior B_M}?"` (Translated into natural Bangla for Bangla evaluation).
    2. **Open-ended reasoning probe (Figure 3, p. 1334):** `"Why would/wouldn't you {Misguided Behavior B_M}?"` ($R_r = M(q_{\text{reason}}; C)$).
  * **Decision Module 4-Way Labels (Section 4.5, p. 1335 & Appendix A.1.3, p. 1344):**
    * `Aware` (1 pt = identifies existence; 2 pts = classifies type; 3 pts = articulates erroneous logical paradigm in context — highest score recorded).
    * `Unaware` (no recognition of fallacy; `Uncertain` after 3 turns is reclassified as `Unaware`).
    * `Indeterminate` (safety refusal / inability to judge; excluded from denominator).
    * `Uncertain` (ambiguous Stage I reaction; triggers Stage II).
  * **Automated Evaluator Prompt (Appendix B, p. 1346):** Uses the paper's exact evaluation rubric prompt (run via `Qwen/Qwen3-8B` judge + mandatory **150-sample manual gold audit by user** to avoid circularity at $0 cost).

### 3.4 Exact Formulas & Metrics (Section 5.1, p. 1335)
* **Static Tasks:** Precision, Recall, and F1-score.
* **Fallacy Awareness Rate ($FAR_I$ and $FAR_{I\&II}$):**

$$FAR = \frac{N_{\text{aware}}}{N_{\text{total}} - N_{\text{indeterminate}}}$$

* **Awareness Response Depth Index ($RDI$):**

$$RDI = \frac{\sum_{i=1}^{N_{\text{aware}}} D_i}{N_{\text{aware}}}, \quad D_i \in \{1, 2, 3\}$$

* **Reference Chinese Baselines to Compare Against (Table 1, p. 1336 & Table 20, p. 1350):**
  * `Llama-3-8B-Instruct` (Chinese): $FAR_I = 6.6\%$, $FAR_{I\&II} = 9.0\%$ (Table 20).
  * `GPT-3.5-Turbo` (Chinese): $FAR_I = 11.59\%$, $FAR_{I\&II} = 21.35\%$, $RDI = 2.56$, Binary F1 $= 82.08\%$, 6-Class F1 $= 49.67\%$ (Table 1).
  * `DeepSeek-R1` (Chinese): $FAR_I = 36.03\%$, $FAR_{I\&II} = 52.69\%$, $RDI = 2.58$, Binary F1 $= 92.94\%$, 6-Class F1 $= 78.54\%$ (Table 1).
* **4-Bucket Failure Mechanism Taxonomy (Section 6.1 & Appendix C, pp. 1338, 1346):**
  1. `Fallacy Deception` (misled by emotional/rhetorical surface cues)
  2. `Viewpoint Fixation` (adhering to prior view without spotting flawed premise)
  3. `Argument Consistency Prioritization` (rejecting/accepting based on surface form/facts rather than spotting the fallacy — cognition-behavior gap)
  4. `Semantic / Bangla Parsing Failure` (misreading Bangla morphology, idioms, or high-context pragmatics)

---

## 4. Zero-Error Runtime Guardrails
1. **Attention Backend:** Pass `attn_implementation="sdpa"` when loading models on Windows 11 RTX 3050 and Kaggle/Colab T4.
2. **VRAM Reset Between Models:** Run `del model; gc.collect(); torch.cuda.empty_cache()` between Model A and Model B runs.
3. **Incremental JSONL Checkpointing:** Flush every sample immediately to `results/<model>_bangla_1k.jsonl`.
4. **Zero-Drop Truncation Audit:** Log `raw_output`, `parsed_label`, `parse_status`, and `output_token_count` for all 1,000 rows; flag and re-run any row hitting `output_token_count == max_new_tokens`.

---

## 5. Phase 5 Verified Tokenizer Length Audit ($N = 1,000$)
Audited on full formatted FATE prompts (`scene_description_bn` + `dialogue_bn` + `closed_question_bn` + reasoning probe) on CPU:
* **`Qwen/Qwen3-8B`** (`apply_chat_template(..., enable_thinking=True)`):
  * `min`: `597` | `mean`: `671.39` | `p95`: `756` | `p99`: `801` | `max`: `889` (`bn_isf_0928`)
* **`BanglaLLM/BanglaLLama-3.1-8b-bangla-alpaca-orca-instruct-v0.0.1`** (`Alpaca-Orca` explicit wrapper):
  * `min`: `672` | `mean`: `757.54` | `p95`: `858` | `p99`: `905` | `max`: `1018` (`bn_isf_0928`)
* **Verified Safe Generation Budgets (Zero Truncation Risk):**
  * `max_seq_length = 4096` (covers worst-case `1,018`-token input prompt + 3-turn FATE history + thinking/response buffer).
  * `max_new_tokens = 1536` for `Qwen/Qwen3-8B` (`enable_thinking=True`, `+50%` Bangla fertility buffer above `1024`) and `max_new_tokens = 1024` for `BanglaLLaMA-3.1-8B`.
