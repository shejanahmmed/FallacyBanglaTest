# Model Optimization & Paper Replication Specification

## 1. Exact Local PC & Free Cloud Compute Specs ($0 Budget)
* **Local Machine (Data Prep, Tokenization Audits & Light Dry-Runs):**
  * **Device Name:** `Shejan` (Acer Nitro 5 AN515-58, Windows 11)
  * **Processor:** 12th Gen Intel(R) Core(TM) i5-12500H (3.10 GHz)
  * **Installed RAM:** 16.0 GB (15.7 GB usable)
  * **Dedicated GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (**4 GB GDDR6 VRAM**, Ampere architecture, Compute Capability 8.6 — supports native `fp16` and `bf16` Tensor Cores, no FP8)
  * **Integrated GPU:** Intel(R) Iris(R) Xe Graphics (128 MB)
  * **Storage:** 943 GB total (~590 GB free)
  * **Local VRAM & RAM Execution Rule:** A 4-bit NF4 8B model requires ~5.2–6.0 GB VRAM including KV cache, which exceeds the 4 GB RTX 3050 limit. Loading an 8B model locally spills layers into the 15.7 GB system RAM via `device_map="auto"` and slows generation 5x–10x. Use the local machine strictly for:
    1. PDF text extraction, stratified 1,000-sample dataset construction, and `LaBSE` back-translation cosine similarity filtering.
    2. Bangla token-length auditing on the longest prompts.
    3. Local pipeline dry-runs (10–20 samples max) before running the full 1,000-sample benchmark on free cloud GPU.
* **Primary Compute (Full 1,000-Sample 8B Evaluation & Any Fine-Tuning):**
  * **Environment:** Google Colab Free Tier or Kaggle Notebooks (**1× NVIDIA Tesla T4, 16 GB GDDR6 VRAM**, Turing architecture, Compute Capability 7.5)
  * **Precision Rule:** Tesla T4 lacks native hardware `bfloat16` acceleration (emulating `bf16` on T4 causes severe slowdown). Always use `bnb_4bit_compute_dtype=torch.float16` and `torch_dtype=torch.float16` on T4; reserve `torch.bfloat16` strictly for local RTX 3050 dry-runs.

---

## 2. Locked Two-Model Lineup & Model-Specific Optimizations

### Model A: Multilingual Reasoning Baseline — `Qwen/Qwen3-8B`
* **Architecture & Size:** 8.2B total parameters (6.95B non-embedding), 36 layers, GQA (32 Q heads, 8 KV heads), 32,768 context length.
* **Required Packages:** `transformers >= 4.51.0`, `bitsandbytes >= 0.46.1`, `accelerate`.
* **4-Bit NF4 Quantization Config (~5.5 GB VRAM on T4):**
  ```python
  bnb_config = BitsAndBytesConfig(
      load_in_4bit=True,
      bnb_4bit_quant_type="nf4",
      bnb_4bit_use_double_quant=True,
      bnb_4bit_compute_dtype=torch.float16,  # Use torch.bfloat16 ONLY on local RTX 3050
  )
  ```
