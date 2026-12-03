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
  * **Storage:** 943 GB total (~590 GB free)
  * **Local Execution Rule:** A 4-bit NF4 8B model requires ~5.2–6.0 GB VRAM including KV cache, exceeding the 4 GB RTX 3050 limit. Use `Shejan` strictly for dataset curation, `LaBSE` similarity filtering, Bangla tokenizer length audits, and 10-sample dry-runs.
* **Primary Compute (Full 1,000-Sample 8B Evaluation):**
  * **Environment:** Google Colab Free Tier or Kaggle Notebooks (**1× NVIDIA Tesla T4, 16 GB GDDR6 VRAM**, Turing architecture, Compute Capability 7.5)
  * **T4 Precision Rule:** Tesla T4 lacks hardware `bfloat16` acceleration. Always use `bnb_4bit_compute_dtype=torch.float16` and `torch_dtype=torch.float16` on T4; reserve `torch.bfloat16` strictly for local RTX 3050 dry-runs.

---

## 2. Locked Two-Model Lineup & Model-Specific Optimizations

### Model A: Multilingual Reasoning Baseline — `Qwen/Qwen3-8B`
* **Architecture & Size:** 8.2B total parameters (6.95B non-embedding), 36 layers, GQA (32 Q heads, 8 KV heads), 32,768 context window.
* **Required Packages:** `transformers >= 4.51.0`, `bitsandbytes >= 0.46.1`, `accelerate`.
* **4-Bit NF4 Quantization Config (~5.5 GB VRAM on T4):**
  ```python
  bnb_config = BitsAndBytesConfig(
      load_in_4bit=True,
      bnb_4bit_quant_type="nf4",
      bnb_4bit_use_double_quant=True,
      bnb_4bit_compute_dtype=torch.float16,  # torch.bfloat16 ONLY on local RTX 3050
  )
  ```
