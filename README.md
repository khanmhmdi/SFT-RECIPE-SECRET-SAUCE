# SFT-RECIPE-SECRET-SAUCE
## OLMO 
## OLMo 3 SFT Fine-Tuning

> **Comprehensive analysis of the OLMo 3 post-training methodology**, extracted from the official paper, documentation, and related research.
>
> **Paper:** [Olmo 3: Open Language Model](https://arxiv.org/abs/2512.13961) | **Code:** [OLMo-core](https://github.com/allenai/OLMo-core) | **Data:** [Dolci Suite](https://huggingface.co/allenai/olmo-3-post-training)

---

## Table of Contents

1. [Model Family Overview](#1-model-family-overview)
2. [SFT vs DPO vs RL — Data Comparison](#2-sft-vs-dpo-vs-rl--data-comparison)
3. [Think SFT Data Sources](#3-think-sft-data-sources)
4. [DPO Data Sources (Delta Learning)](#4-dpo-data-sources-delta-learning)
5. [RL Data Sources by Domain](#5-rl-data-sources-by-domain)
6. [The 5-Step Data Curation Pipeline](#6-the-5-step-data-curation-pipeline)
7. [The 6 Heuristic Filters](#7-the-6-heuristic-filters)
8. [Regeneration by Data Type](#8-regeneration-by-data-type)
9. [Data Mixture Optimization Framework](#9-data-mixture-optimization-framework)
10. [SFT Ablation Results](#10-sft-ablation-results)
11. [Negative Ablations](#11-negative-ablations)
12. [Think SFT Hyperparameters](#12-think-sft-hyperparameters)
13. [Instruct SFT Hyperparameters](#13-instruct-sft-hyperparameters)
14. [Infrastructure Comparison](#14-infrastructure-comparison)
15. [Speedup Techniques](#15-speedup-techniques)
16. [Model Merging Process](#16-model-merging-process)
17. [Cost Breakdown](#17-cost-breakdown)
18. [The Repetition Paradox](#18-the-repetition-paradox)
19. [OpenAI Query Taxonomy](#19-openai-query-taxonomy)
20. [Complete Post-Training Pipeline](#20-complete-post-training-pipeline)
21. [Key Findings Summary](#21-key-findings-summary)

---

## 1. Model Family Overview

| Model Variant | Size | Base Model | SFT Dataset | DPO Dataset | RL Dataset | Purpose |
|:-------------|:----:|:----------|:------------|:------------|:-----------|:--------|
| **OLMo 3 Think** | 7B, 32B | OLMo 3 Base | Dolci-Think-SFT | Dolci-Think-DPO | Dolci-Think-RL | Step-by-step reasoning |
| **OLMo 3 Instruct** | 7B, 32B | OLMo 3 Think SFT | Dolci-Instruct-SFT | Dolci-Instruct-DPO | Dolci-Instruct-RL | Chat, tool use, no thinking traces |
| **OLMo 3 RL-Zero** | 7B | OLMo 3 Base | — | — | Dolci-RL-Zero | RL directly from base (research) |
| **OLMo 3.1 Think** | 32B | OLMo 3 Think | Same as Think | Same as Think | Extended RL (2300 steps) | Improved reasoning |

---

## 2. SFT vs DPO vs RL — Data Comparison

| Aspect | SFT | DPO | RL |
|:-------|:----|:----|:---|
| **Data Format** | (prompt, answer) pairs | (prompt, chosen, rejected) triplets | Prompts only |
| **Answer Source** | Human-written or model-generated (DeepSeek-R1, QwQ-32B) | Two models of different quality (Qwen3 32B vs 0.6B) | Model generates during training |
| **Dataset Size** | ~2.3M examples | ~200K pairs | ~105K prompts |
| **Training Goal** | Imitate good reasoning | Learn preference (good > bad) | Optimize via verifiable rewards |
| **New Data Created?** | Yes, 3 new datasets | Yes, delta learning pairs | Yes, filtered prompts |
| **Verification Method** | Correctness checks, test cases | Contrast strength (GPT-4.1 judged) | Verifiable rewards (math verifiers, code test cases) |
| **Domains Covered** | Math, code, chat, safety, IF, multilingual | All domains | Math, code, IF, general chat |
| **Epochs** | 2 | 1 (early stopping critical) | 750-2300 steps |
| **Learning Rate** | Swept 4 candidates | 5×10⁻⁶ to 1×10⁻⁵ | Task-specific |

---

## 3. Think SFT Data Sources

| Domain | Dataset Name | Count (32B) | License | Source/Generation Method |
|:-------|:------------|:-----------:|:--------|:------------------------|
| **Math** | OpenThoughts3 Math | 752,997 | Apache 2.0 | Extended to 32K context, kept 16X repetition |
| **Math** | SYNTHETIC-2 SFT-Verified | 104,569 | Apache 2.0 | Verified math problems |
| **Math** | OpenThoughts3 STEM | 99,269 | Apache 2.0 | Science reasoning subset |
| **Code** | Nemotron Post-training Code | 113,777 | CC BY 4.0 | NVIDIA code problems |
| **Code** | OpenThoughts3 Code | 88,900 | Apache 2.0 | Downsampled to 16X max repetition |
| **Code** | **Dolci Think Python Algorithms** | 466,677 | ODC-BY-1.0 | **NEW** — QwQ-32B generated, GPT-4.1 verified |
| **Chat** | WildChat | 76,209 | ODC-BY-1.0 | English only, filtered |
| **Chat** | OpenAssistant Guanaco | 6,647 | Apache 2.0 | Reused from Tülu 3 |
| **Precise IF** | **Dolci Think Persona Precise IF** | 220,530 | ODC-BY-1.0 | **NEW** — personas from Nemotron |
| **Precise IF** | **Dolci Think Precise IF** | 135,722 | ODC-BY-1.0 | **NEW** — multi-constraint tasks |
| **Safety** | CoCoNot | 9,549 | ODC-BY-1.0 | Safety classification |
| **Safety** | WildGuardMix | 36,673 | Apache 2.0 | Toxic content detection |
| **Safety** | WildJailbreak | 40,002 | ODC-BY-1.0 | Jailbreak attempts |
| **Multilingual** | Aya | 97,156 | Apache 2.0 | Non-English chat |
| **Other** | TableGPT | 4,973 | MIT | Data transformation |
| **Other** | Olmo Identity Prompts | 290 | — | 5 repetitions per prompt |
| **TOTAL** | | **~2.25M prompts** | | |

---

## 4. DPO Data Sources (Delta Learning)

| Method | Chosen (Good Answer) | Rejected (Bad Answer) | How Pairs Created | Count |
|:-------|:--------------------|:---------------------|:------------------|:------|
| **Delta Learning Heuristic** | Qwen3 32B (thinking mode) | Qwen3 0.6B (thinking mode) | Same prompt, different model sizes | ~200K |
| **Delta-Aware GPT-Judged** | GPT-4.1 judged best | GPT-4.1 judged worst | GPT-4.1 ranks multiple responses | Additional |

> **Key Principle:** The "gap" between chosen and rejected must be large enough for the model to learn, but not so large that the model can't improve the rejected answer.

---

## 5. RL Data Sources by Domain

| Domain | Datasets Used | Prompt Count | Reward Type |
|:-------|:-------------|:------------:|:------------|
| **Math** | Open-Reasoner-Zero, DAPO-Math, AceReason-Math, etc. | ~30K | Verifiable (exact answer match) |
| **Code** | AceCoder, KlearReasoner-Code, etc. | ~20K | Verifiable (test case pass) |
| **Precise IF** | Multi-constraint instruction following | Included in math/code | Verifiable (constraint check) |
| **General Chat** | Tülu 3 SFT, Wildchat, Multi-Subject RIVR | ~38K | LM-judge (GPT-4.1 scores) |
| **Safety** | — | Included | Rule-based |

---

## 6. The 5-Step Data Curation Pipeline

| Step | Action | Applied To | Tools/Methods |
|:----:|:-------|:-----------|:--------------|
| **1** | **Prompt Sourcing** | Collect from public datasets | All data | OpenThoughts3, Nemotron, Tülu 3, etc. |
| **2** | **Re-generating Completions** | Replace low-quality answers with high-quality ones | Incomplete or low-quality subsets | DeepSeek-R1, QwQ-32B |
| **3** | **Correctness Filtering** | Verify answers are correct | Math, code, precise IF | Test cases, math verifiers, constraint checkers |
| **4** | **Heuristic Filtering** | Apply 6 rules to remove bad data | All data | Automated + manual |
| **5** | **Topic Filtering** | Remove irrelevant topics | All data | OpenAI query taxonomy classification |

---

## 7. The 6 Heuristic Filters

| # | Filter Rule | What Gets Removed | Detection Method |
|:-:|:------------|:-----------------|:-----------------|
| 1 | Non-commercial or unclear licenses | Data with restrictive licenses | License metadata check |
| 2 | Incomplete reasoning chains | Answers that stop mid-thought | Check for truncation markers |
| 3 | Domain-specific inaccuracies | Wrong answers in non-verifiable domains | Manual sampling + automated checks |
| 4 | Mentions of other model developers | "As an AI assistant from OpenAI..." | Regex pattern matching |
| 5 | Excessive repetition | Same phrase repeated >N times | Token overlap detection |
| 6 | Excessive Chinese characters or political values | Non-English or sensitive content | Language detection + content filtering |

---

## 8. Regeneration by Data Type

| Data Type | Regenerated? | Model Used | Verification | Why |
|:----------|:-----------:|:----------|:-------------|:----|
| Math with incomplete traces | **Yes** | QwQ-32B | Discard if still incomplete | Original traces were cut off at 16K |
| Code (Dolci Python Algorithms) | **Yes** | QwQ-32B | GPT-4.1 synthetic test cases | New dataset needed fresh generation |
| Chat & Safety | **Yes** | DeepSeek-R1 | Manual inspection | Needed high-quality conversational data |
| Precise IF | **Yes** | QwQ-32B | Constraint verifiers | Needed constraint-aware reasoning |
| Science | **Yes** | DeepSeek-R1 | Manual + automated | Needed detailed reasoning |
| Already complete data (OpenThoughts3) | **No** | — | Kept as-is | Quality was already good |

---

## 9. Data Mixture Optimization Framework

### Part 1: Parallel (Distributed) Feedback Loops

| Aspect | Details |
|:-------|:--------|
| **Goal** | Test each data source quickly and cheaply |
| **Method** | Start with 100K base mix, add ONE source, train 100B domain + 100B base tokens |
| **Scale** | Small scale = fast feedback (hours instead of days) |
| **Parallel** | Test many sources simultaneously |

### Part 2: Centralized Integration Tests

| Aspect | Details |
|:-------|:--------|
| **Goal** | Validate that good individual sources work well together |
| **Method** | Combine all passing sources in 100B token mix, train full model |
| **Check** | Negative interactions (two good sources that hurt each other) |
| **Iterations** | 5 rounds for midtraining, similar for SFT |

---

## 10. SFT Ablation Results

| Mix Variant | Avg Score | MMLU | BBH | GPQA | Zebra | MATH | CHE | MBPP | AE | IFEval | Finding |
|:------------|:---------:|:----:|:---:|:----:|:-----:|:----:|:---:|:----:|:--:|:------:|:--------|
| Base mix only | 39.2 | 52.4 | 48.7 | 31.0 | 21.0 | 74.6 | 35.4 | 34.7 | 19.0 | 35.7 | Starting point |
| + Aya | 41.9 | 54.4 | 55.7 | 33.9 | 22.7 | 74.0 | 30.5 | 36.0 | 30.2 | 39.6 | Multilingual helps |
| + WildChat & OpenAssistant | 44.2 | 58.3 | 53.3 | 31.7 | 25.8 | 74.0 | 28.7 | 38.4 | 38.5 | 48.8 | Chat data helps |
| + Persona Precise IF | 45.9 | 64.1 | 55.1 | 31.3 | 25.1 | 74.5 | 25.0 | 33.9 | 34.2 | 70.4 | Personas help IF |
| + Safety | 40.9 | 53.8 | 49.7 | 30.1 | 22.0 | 74.2 | 31.7 | 33.1 | 33.0 | 40.9 | Safety hurts reasoning |
| + SYNTHETIC-2 | 47.3 | 66.5 | 54.0 | 35.5 | 27.8 | 82.0 | 39.6 | 39.7 | 26.9 | 53.4 | Synthetic math helps most |

---

## 11. Negative Ablations

| Change | Result | Lesson Learned |
|:-------|:-------|:---------------|
| Swap base code to Nemotron Code | 34.5 (-4.7) | Nemotron code is worse for reasoning |
| Swap base code to Dolci Python Algorithms | 36.9 (-2.3) | Too much synthetic code hurts |
| Add 50K code pairs to DPO | Hurt code performance | More preference data ≠ better |

---

## 12. Think SFT Hyperparameters

| Parameter | 7B Think SFT | 32B Think SFT |
|:----------|:------------:|:-------------:|
| **Total Tokens** | ~4.6B (2.3B × 2 epochs) | ~4.6B (2.3B × 2 epochs) |
| **Learning Rate** | 4 candidates swept | 4 candidates swept |
| **Batch Size** | 1M tokens | 1M tokens |
| **Max Sequence Length** | 32K | 32K |
| **Epochs** | 2 | 2 |
| **Packing** | Yes | Yes |
| **Warmup** | Linear, first 3% of steps | Linear, first 3% of steps |
| **Cooldown** | Linear to 0 over remaining steps | Linear to 0 over remaining steps |
| **Weight Decay** | 0 | 0 |
| **Gradient Clipping** | 0 | 0 |
| **Precision** | bfloat16 | bfloat16 |
| **Framework** | OLMo-core | OLMo-core |
| **GPUs** | 256 | 256 |
| **Training Time per LR** | 36 hours | 36 hours |

---

## 13. Instruct SFT Hyperparameters

| Parameter | Value |
|:----------|:------|
| **Total Tokens** | ~3.4B |
| **Learning Rate** | 8.0 × 10⁻⁵ |
| **Batch Size** | 1M tokens |
| **Max Sequence Length** | 32K |
| **Epochs** | 2 |
| **Packing** | Yes |
| **Warm-start From** | Think SFT checkpoint (step 42856) |
| **Steps** | 3,252 |
| **Precision** | bfloat16 |

---

## 14. Infrastructure Comparison

| Metric | OLMo 2 (Open Instruct) | OLMo 3 (OLMo-core) | Improvement |
|:-------|:----------------------:|:------------------:|:-----------:|
| Throughput | 881 tok/sec/GPU | 7,700 tok/sec/GPU | **8.7x** |
| MFU (Model FLOPs Utilization) | 0.30% | ~43% | **143x** |
| MBU (Memory Bandwidth Utilization) | 12.90% | ~43% | **3.3x** |

---

## 15. Speedup Techniques

| Technique | What It Does |
|:----------|:-------------|
| `torch.compile()` | JIT compilation of PyTorch graphs |
| Custom attention kernels (FlashAttention) | Faster attention computation |
| Custom language modeling head kernels | Faster output projection |
| Asynchronous metric gathering | No blocking on metrics |
| Asynchronous checkpoint writing | No blocking on I/O |
| Packing sequences | Better GPU utilization (no padding waste) |

---

## 16. Model Merging Process

| Step | Action | Details |
|:----:|:-------|:--------|
| 1 | Train 4 models in parallel | Different learning rates, same data |
| 2 | Each on 256 GPUs | For 36 hours |
| 3 | Evaluate all 4 | Full benchmark suite |
| 4 | Qualitative "vibe checks" | Manual inspection of outputs |
| 5 | Pick best 2 | Based on quant + qual evaluation |
| 6 | Merge linearly | `merged = α × A + (1-α) × B` |
| 7 | Final checkpoint | Combined strengths of both |

---

## 17. Cost Breakdown

| Stage | GPUs | Time | Cost (at $2/H100/hr) |
|:------|:-----|:-----|:---------------------|
| SFT (4 LR sweeps) | 1024 (256 × 4) | 36 hours | ~$73,728 |
| Evaluation + merging | — | 12 hours | — |
| **Total SFT** | | **~2 days** | **~$75K** |
| DPO (sweep) | 256 (64 × 4) | 18 hours | ~$18,432 |
| RL (initial) | 224 | 5 days | ~$53,760 |
| RL (extended for 3.1) | 224 | 21 days | ~$225,792 |
| **Total Post-Training** | | **~9 days** | **~$350K+** |

---

## 18. The Repetition Paradox

| Configuration | Samples | Epochs | Total Updates | Avg Accuracy | Finding |
|:--------------|:-------:|:------:|:-------------:|:------------:|:--------|
| Standard | 51,200 | 1 | 51,200 | 17% | Baseline |
| Moderate repetition | 1,600 | 32 | 51,200 | 39% | Repetition helps |
| Extreme repetition | 400 | 128 | 51,200 | **Best** | More epochs on less data wins |

> **Source:** Follow-up research using OLMo 3 (arXiv:2602.11149)

---

## 19. OpenAI Query Taxonomy

### Categories Removed

| Category | Why Removed |
|:---------|:------------|
| Image generation | OLMo 3 is text-only |
| Audio generation | Text-only model |
| Video generation | Text-only model |
| 3D modeling | Text-only model |

### Categories Kept

- Math
- Code
- Science
- Chat
- Instruction following
- Safety

---

## 20. Complete Post-Training Pipeline

| Stage | Input | Output | Data | Key Technique |
|:------|:------|:-------|:-----|:--------------|
| **Base Model** | Pretraining + Midtraining + Long-context | OLMo 3 Base | 6T + 100B + 50-100B tokens | Dolma 3 Mix |
| **SFT** | Base Model | Think SFT | ~2.3M examples | Imitation learning |
| **DPO** | Think SFT | Think DPO | ~200K pairs | Delta Learning |
| **RL** | Think DPO | Think RL | ~105K prompts | Verifiable rewards |
| **Instruct SFT** | Think SFT | Instruct SFT | ~3.4B tokens | Warm-start from Think |
| **Instruct DPO** | Instruct SFT | Instruct DPO | Contrastive pairs | Multi-turn + length control |
| **Instruct RL** | Instruct DPO | Instruct RL | Prompts | Verifiable + LM-judge |

---

## 21. Key Findings Summary

| Finding | Evidence | Implication |
|:--------|:---------|:------------|
| All data sources help at least one benchmark | Ablation results | Diversity > aggressive filtering |
| 2 epochs is optimal | Fixed in all experiments | Avoid overfitting |
| Model merging improves over single best | Final checkpoint is merged | Combine different loss landscape modes |
| Think SFT → Instruct SFT transfer works | Instruct warm-started from Think | Reasoning transfers without thinking traces |
| DPO is better RL starting point than SFT | Further SFT hurts, DPO helps | DPO "softens" model for RL |
| More DPO data can hurt | 50K code pairs decreased performance | Quality of contrast > quantity |
| Packing sequences is critical | Enabled in all SFT | Better GPU utilization |
| Safety data hurts reasoning | -5.0 points in ablation | Trade-off between safety and reasoning |
| 8x infrastructure speedup | OLMo-core vs Open Instruct | More experiments = better results |
| Repetition beats scale | 128 epochs on 400 samples > 1 epoch on 51K | Data quality > data quantity |

---

## References

| Resource | Link |
|:---------|:-----|
| **OLMo 3 Paper** | [arxiv:2512.13961](https://arxiv.org/abs/2512.13961) |
| **OLMo-core (training code)** | [github.com/allenai/OLMo-core](https://github.com/allenai/OLMo-core) |
| **Open Instruct (post-training)** | [github.com/allenai/open-instruct](https://github.com/allenai/open-instruct) |
| **Dolci Suite (data)** | [huggingface.co/allenai/olmo-3-post-training](https://huggingface.co/allenai/olmo-3-post-training) |
| **Repetition Advantage Paper** | [arxiv:2602.11149](https://arxiv.org/abs/2602.11149) |
| **mergekit (model merging)** | [github.com/arcee-ai/mergekit](https://github.com/arcee-ai/mergekit) |

---

# OTHER PAPERS REVIEW
# Small LLM SFT Papers - Comprehensive Survey

> A curated collection of research papers on supervised fine-tuning (SFT) of small language models (2B–4B parameters) for reasoning, multilingual adaptation, domain specialization, and general capability preservation.

---

## Table of Contents

- [Core SFT Methods](#core-sft-methods)
- [Data-Efficient SFT & Generalization](#data-efficient-sft--generalization)
- [Practical Training Guides](#practical-training-guides)
- [Language Specialization](#language-specialization)
- [Summary by Technique](#summary-by-technique)
- [Validated Recipe for Language Specialization](#validated-recipe-for-language-specialization)

---

## Core SFT Methods

### 1. Phi-4-Mini-Reasoning: Exploring the Limits of Small Reasoning Language Models in Math

| Field | Details |
|-------|---------|
| **Paper** | Phi-4-Mini-Reasoning: Exploring the Limits of Small Reasoning Language Models in Math |
| **Venue/Date** | arXiv, Apr 2025 |
| **Model Scale** | 3.8B (Phi-4-Mini) |
| **Methodology** | Four-stage recipe: (1) Large-scale mid-training on distilled long-CoT data with packing (16K seq, 1e-5 LR, 5 epochs), (2) SFT on high-quality subset without packing (20K seq), (3) Rollout DPO using rejected samples as dis-preferred pairs (5e-7 LR, 1 epoch), (4) GRPO with verifiable rewards (5e-7 LR, 25K seq). Includes prompt optimization, reward rebalancing via oversampling/filtering, and temperature annealing (1.0 → 0.6). |
| **Key Innovation** | Distillation as mid-training before SFT; repurposing rejected rollouts for preference learning; stability fixes for small-model RL. |
| **Experiment Details** | Evaluated on AIME24, MATH-500, GPQA Diamond. Batch size 128 for distillation stages. Compared against DeepSeek-R1-Distill-Qwen-7B, Bespoke-Stratos-7B, OpenThinker-7B. Pass@k metric used to measure reasoning boundary. |
| **Conclusion** | A carefully designed multi-stage training recipe with large-scale high-quality CoT data can unlock strong reasoning in a 3.8B model, outperforming models nearly twice its size. Naive distillation of small high-quality datasets causes degradation in SLMs. |

---

### 2. SASFT: Sparse Autoencoder-guided Supervised Finetuning

| Field | Details |
|-------|---------|
| **Paper** | SASFT: Sparse Autoencoder-guided Supervised Finetuning to Mitigate Unexpected Code-Switching in LLMs |
| **Venue/Date** | ICLR 2026, arXiv Feb 2026 |
| **Model Scale** | 2B (Gemma-2-2b), 1.7B (Qwen3-1.7B), 8B, 9B |
| **Methodology** | Two-stage: (1) Train SAEs on residual streams to identify language-specific features. (2) Add auxiliary loss `L_reduce = ReLU(f_s - α_j)` during SFT, where `f_s` is pre-activation of target language feature. Applied across multiple layers. Standard CE + λ·L_reduce. |
| **Key Innovation** | First mechanistic analysis of code-switching using SAEs; teaching model to suppress irrelevant language features during training rather than inference-time intervention. |
| **Experiment Details** | Tested on 5 models (Gemma-2, Llama-3.1, Qwen-3) across 3 languages (Chinese, Russian, Korean). Evaluated on MMLU, HumanEval, Flores-200. Code-switching ratio measured via script-based detection. |
| **Conclusion** | SASFT reduces unexpected code-switching by >50% (up to 100% elimination) while maintaining or improving multilingual benchmark performance. |

---

### 3. Resource-Efficient Fine-Tuning of LLaMA-3.2-3B for Medical Chain-of-Thought Reasoning

| Field | Details |
|-------|---------|
| **Paper** | Resource-Efficient Fine-Tuning of LLaMA-3.2-3B for Medical Chain-of-Thought Reasoning |
| **Venue/Date** | arXiv, Oct 2025 |
| **Model Scale** | 3B (Llama-3.2-3B Instruct) |
| **Methodology** | QLoRA fine-tuning on medical CoT dataset using Unsloth framework. LoRA rank 16, 4-bit quantization. Seq length 2048, batch size 4 with gradient accumulation, AdamW LR=2e-4 cosine decay, 2 epochs on Kaggle T4/P100 GPUs. |
| **Key Innovation** | Demonstrates feasibility of domain-specific CoT adaptation on consumer GPUs; proof-of-concept for resource-constrained medical AI. |
| **Experiment Details** | Dataset: FreedomIntelligence/medical-o1-reasoning-SFT (90/10 split). Evaluated with ROUGE-L. Tracked via Weights & Biases. Model released on HuggingFace. |
| **Conclusion** | QLoRA on 3B model preserves reasoning style and interpretability without degradation. ROUGE-L stable at 0.3052. Reproducible pipeline for low-resource medical AI research. |

---

### 4. Small Language Models for Efficient Agentic Tool Calling

| Field | Details |
|-------|---------|
| **Paper** | Small Language Models for Efficient Agentic Tool Calling: Outperforming Large Models with Targeted Fine-tuning |
| **Venue/Date** | arXiv, Dec 2025 (AAAI 2026) |
| **Model Scale** | 350M (OPT-350M) |
| **Methodology** | Single-epoch SFT with HuggingFace TRL SFTTrainer on ToolBench dataset (187,542 examples). LR=5e-5, warmup 100 steps, effective batch size 32 (gradient accumulation 4), gradient clipping 0.3, FP16, AdamW weight decay 0.01. Trained on SageMaker ml.g5.8xlarge. |
| **Key Innovation** | Shows that extreme parameter efficiency (350M) can outperform 175B+ models on specialized tool-calling through targeted domain-focused training. |
| **Experiment Details** | Evaluated on 6 ToolBench categories (G1/G2/G3 instruction/tool/category), 1,100 test queries. Compared against ChatGPT-CoT, ToolLLaMA-DFS, ToolLLaMA-CoT, Claude-CoT. ToolEval with ChatGPT-as-judge. |
| **Conclusion** | Fine-tuned 350M model achieves 77.55% pass rate, outperforming all baselines by 47-75%. Task-specific optimization beats scale for structured tool manipulation. |

---

## Data-Efficient SFT & Generalization

### 5. The Best Instruction-Tuning Data are Those That Fit (GRAPE)

| Field | Details |
|-------|---------|
| **Paper** | The Best Instruction-Tuning Data are Those That Fit |
| **Venue/Date** | NeurIPS 2025, arXiv Feb 2025 |
| **Model Scale** | 8B (Llama-3.1-8B, Mistral-7B, Qwen-2.5-7B, Llama-3.2-3B) |
| **Methodology** | For each instruction, gather multiple candidate responses from various LLMs. Compute conditional probability π_θ(y\|x) using target base model. Select highest-probability response. Then standard SFT. No new generation needed. |
| **Key Innovation** | Model-distribution-aligned data selection: in-distribution responses > strongest teacher model responses. Simple, scalable, no gradient computation needed. |
| **Experiment Details** | Controlled: UltraInteract-SFT (~80K instructions, >280K responses from 6 models including Llama-3.1-405B). Realistic: Tulu-3 + OLMo-2 mixture (350.4K instructions, 1.03M pairs). Evaluated on HumanEval, MBPP, LeetCode, MATH, GSM-Plus, TheoremQA, BBH, MMLU, AlpacaEval-V2. |
| **Conclusion** | GRAPE outperforms 3× larger datasets (up to 17.3% gain) and responses from strongest model (up to 13.8% gain). With 1/3 data and half epochs, surpasses Tulu3-SFT by 3.5%. |

---

### 6. Diversity in Large Language Models under Supervised Fine-Tuning (TOFU)

| Field | Details |
|-------|---------|
| **Paper** | Diversity in Large Language Models under Supervised Fine-Tuning |
| **Venue/Date** | arXiv, Apr 2026 |
| **Model Scale** | 1.5B–14B (Qwen-2.5-Math-1.5B, OLMo-2-13B, Mistral-12B, Llama-3.1-8B, Phi-4-14B, Qwen-3-8B, Pythia-12B) |
| **Methodology** | Proposes Tempered Focal (TOFU) loss: `L_TOFU = -E_q[g(p̂,γ)·β·log(p^β)]`, where g is focal scaling function (detached), p^β is temperature-scaled distribution. Combines GEM (temperature-scaled CE) with Focal Loss weighting. QLoRA 4-bit NF4 for experiments. |
| **Key Innovation** | Addresses both ignorance (neglect of low-frequency patterns) and forgetting (pretrained knowledge erosion) through adaptive gradient scaling. Theoretically derives gradient equivalence. |
| **Experiment Details** | SFT on Alpaca, UltraFeedback, NuminaMath-CoT (100K samples). Evaluated on Short Stories, Small Prompts, NoveltyBench (diversity); MATH500, GSM8K, MinervaMath (reasoning); ARC, MMLU (factuality); Malicious Instruct, HarmBench (safety). Metrics: Self-BLEU, Distinct, LLM-as-judge, Pass@k, ASR. |
| **Conclusion** | TOFU achieves best diversity-quality trade-off across all models. Focal Loss alone improves diversity over CE. λ-PR reaches highest diversity but degrades quality. TOFU consistently outperforms GEM and λ-PR. |

---

### 7. Selective Self-to-Supervised Fine-Tuning (S3FT)

| Field | Details |
|-------|---------|
| **Paper** | Selective Self-to-Supervised Fine-Tuning for Generalization in Large Language Models |
| **Venue/Date** | NAACL 2025 Findings, arXiv Feb 2025 |
| **Model Scale** | 7B–70B (Llama-2-7B, Llama-3.1-8B, Qwen-2.5-7B, Mistral-7B, Llama-3.1-70B) |
| **Methodology** | For each (x_i, y_i): generate ŷ_i = M_θ(x_i). If correct, use (x_i, ŷ_i). If incorrect, prompt model to paraphrase y_i into ỹ_i = M_θ([x_i; y_i]). If equivalent, use (x_i, ỹ_i); else use original (x_i, y_i). LoRA fine-tuning (rank 8, scaling 16, dropout 0.1). |
| **Key Innovation** | Replaces gold responses with model's own correct generations or paraphrased versions to stay closer to model distribution, reducing distribution shift. |
| **Experiment Details** | Datasets: MMLU (professional), TruthfulQA (trivia), Hellaswag (commonsense), BBH (reasoning), HumanEval (code), GSM8K (math). Evaluated in-domain and out-of-domain generalization. Compared against standard SFT, SFT+KL, SFT+LoRA. |
| **Conclusion** | Reduces average generalization drop from 4.4 points (standard SFT) to 2.5 points on MMLU, TruthfulQA, Hellaswag. Improves in-domain accuracy while better preserving out-of-domain performance. |

---

## Practical Training Guides

### 8. Tower+: Bridging Generality and Translation Specialization

| Field | Details |
|-------|---------|
| **Paper** | Tower+: Bridging Generality and Translation Specialization in Multilingual LLMs |
| **Venue/Date** | arXiv, Jun 2025 |
| **Model Scale** | 2B, 9B, 72B (based on Qwen-2.5 and Gemma-2) |
| **Methodology** | Four-stage: (1) CPT on 32B tokens (66% mono, 33% parallel, 1% instruction) across 27 languages, merge back to base. (2) SFT on 1.3M samples (22% translation, 78% general: math, code, QA, creative). Multi-teacher answer selection via reward model. (3) WPO with off-policy + on-policy + human post-edit preferences. (4) GRPO with verifiable rewards on translation tasks. |
| **Key Innovation** | First systematic study balancing translation specialization and general chat. Rebalanced SFT corpus prevents catastrophic forgetting. Post-edit preferences for MT quality. |
| **Experiment Details** | Evaluated on WMT24++ (55 languages, XCOMET-XXL), M-ArenaHard (multilingual chat), IFEval (instruction following), IF-MT (novel benchmark for translation + instruction following). Compared against GPT-4o, Claude-3.7, Llama-3.3-70B, Qwen-2.5-72B, Tower-v2. |
| **Conclusion** | Tower+ 2B matches Llama-3.3 translation and outperforms Tower-v2-70B on general chat. Tower+ 72B competitive with GPT-4o on both axes. Pareto frontier achieved through careful data balancing and staged training. |

---

### 9. Entropy-Adaptive Fine-Tuning (EAFT)

| Field | Details |
|-------|---------|
| **Paper** | Entropy-Adaptive Fine-Tuning: Resolving Confident Conflicts to Mitigate Forgetting |
| **Venue/Date** | arXiv, Jan 2026 |
| **Model Scale** | 4B–32B (Qwen3-4B, GLM4-9B, Qwen2.5-14B, Qwen2.5-32B) |
| **Methodology** | Identifies 'Confident Conflicts' (low entropy + low probability tokens) as cause of forgetting. Proposes EAFT loss: `L_EAFT = -Σ_t H̃_t · log P_θ(y_t\|x,y_{<t})`, where `H̃_t = H^{top-20}_t / ln(20)` is normalized entropy gating. Suppresses gradients on confident conflicts, allows learning on uncertain tokens. |
| **Key Innovation** | Uses entropy (not just probability) to distinguish epistemic uncertainty from knowledge conflicts. Soft gating mechanism avoids hard masking data loss. |
| **Experiment Details** | Domains: Math (NuminaMath, BigMathVerified, Nemotron-CrossThink, 19K samples), Medical, Agentic. Evaluated on AIME24/25, GSM8K (target); MMLU, IFEval, CLUEWSC (general). Compared against SFT, SFT+KL, FLOW, DFT, TALR. 3 independent runs averaged. |
| **Conclusion** | EAFT matches SFT on target tasks while significantly mitigating catastrophic forgetting (up to 4.6 point recovery on general benchmarks). Robust across model families and scales. |

---

### 10. A Guide For Supervised Fine-Tuning Small LLMs

| Field | Details |
|-------|---------|
| **Paper** | Unveiling the Secret Recipe: A Guide For Supervised Fine-Tuning Small LLMs |
| **Venue/Date** | arXiv, Dec 2024 |
| **Model Scale** | 3B–7B (Granite 3B/7B, Llama-3.2-3B, Mistral-7B) |
| **Methodology** | Systematic empirical study varying: batch sizes (128, 3840, 7680), learning rates (1e-6 to 1e-4), LR schedules (constant vs cosine), warmup (0, 25, 100 steps), training strategies (stacked vs phased). LAB and TULU hyperparameter configs compared. |
| **Key Innovation** | Challenges TULU and Orca practices with large-scale controlled experiments. Early training dynamics (low gradient norm, high loss) predict final performance. |
| **Experiment Details** | Datasets: Instruction-following (308K), foundational knowledge (231K), complex skills (286K), TULU mixture v2, synthetic math/reasoning/code. Evaluated on MMLU, MTBench, Open LLM Leaderboard v2 (BBH, MATH, MuSR, GPQA), ARC, GSM8K. Trained on multi-GPU clusters. |
| **Conclusion** | Larger batch sizes + lower LR improve performance. Stacked training ≈ phased but more sample-efficient. Constant LR ≈ cosine decay. Warmup optional. Early gradient norms are strong predictors of final performance, enabling early stopping. |

---

## Language Specialization

### 11. ReasonXL: Shifting LLM Reasoning Language Without Sacrificing Performance

| Field | Details |
|-------|---------|
| **Paper** | Shifting LLM Reasoning Language Without Sacrificing Performance |
| **Venue/Date** | arXiv, Apr 2026 |
| **Model Scale** | 3B (SmolLM3-3B) |
| **Methodology** | Two-stage: (1) SFT on parallel reasoning traces in target language (DE/IT/FR/ES). Completion-only loss, 2 epochs, packed 16K seq, AdamW cosine. (2) Dr. GRPO recovery on translated MATH/GSM8K with verifiable rewards to restore reasoning quality lost during language shift. |
| **Key Innovation** | First to shift reasoning language from English without performance loss. SFT causes 5-10 point science drop; RL fully recovers it. |
| **Experiment Details** | Evaluated on MATH, GSM8K, GPQA, MMLU-Pro, MMLU (STEM), ARC-Challenge. Language compliance measured via regex detection of target language tokens. Compared base model, SFT-only, and SFT+RL pipeline. |
| **Conclusion** | SFT alone achieves 100% target-language reasoning compliance but degrades science reasoning. Adding Dr. GRPO recovers all lost performance, matching or exceeding base model while reasoning entirely in target language. |

---

### 12. Luth: Efficient French Specialization for Small Language Models

| Field | Details |
|-------|---------|
| **Paper** | Luth: Efficient French Specialization for Small Language Models and Cross-Lingual Transfer |
| **Venue/Date** | EACL 2026, arXiv Oct 2025 |
| **Model Scale** | 0.6B–1.7B (Qwen3-0.6B, Qwen3-1.7B, LFM2 variants) |
| **Methodology** | Full fine-tuning (not LoRA) on curated French SFT dataset (Luth-SFT: French translations of Tulu 3, Aya, Smoltalk2). 3 epochs, seq 16K, LR=2e-5, batch 24, cosine 10% warmup, Axolotl on single H100. Model merging with base checkpoint post-training. |
| **Key Innovation** | Full fine-tuning superior to LoRA for sub-2B models on language-specific morphology. Cross-lingual transfer improves English performance after French specialization. |
| **Experiment Details** | Evaluated on 6 French benchmarks: FQuAD (QA), French MMLU (knowledge), French MT-Bench (instruction), French Math (reasoning), French HumanEval (code), French XLSum (summarization). English benchmarks also tested. |
| **Conclusion** | State-of-the-art on all French benchmarks for sub-2B models. English performance improves through cross-lingual transfer. Full fine-tuning + model merging is optimal for deep language adaptation at small scale. |

---

### 13. Fine Tuning Methods for Low-resource Languages (Swedish Gemma)

| Field | Details |
|-------|---------|
| **Paper** | Fine Tuning Methods for Low-resource Languages |
| **Venue/Date** | arXiv, Oct 2025 |
| **Model Scale** | 2B (Gemma-2-2B) |
| **Methodology** | LoRA fine-tuning (rank 8) on 500 hand-crafted Swedish prompt-response pairs covering culture, language, education, translation. Combined with RAG for external knowledge. Manual review for grammatical correctness. |
| **Key Innovation** | Demonstrates extreme data efficiency: meaningful adaptation possible with only 500 samples when combined with retrieval augmentation. |
| **Experiment Details** | Qualitative evaluation on Swedish cultural knowledge, translation accuracy, and conversational fluency. Compared against base Gemma-2-2B. |
| **Conclusion** | Even with extremely limited data (500 samples) and small models (2B), meaningful language adaptation is achievable via LoRA + RAG. Scaling to thousands of samples improves robustness. |

---

### 14. ArGemma: Arabic Language Adaptation

| Field | Details |
|-------|---------|
| **Paper** | ArGemma: Arabic Language Adaptation |
| **Venue/Date** | Google Gemma Impact Challenge 2025 |
| **Model Scale** | 2B, 9B (Gemma) |
| **Methodology** | Fine-tuned Gemma for Arabic translation, summarization, storytelling, and dialogue. Multiple techniques to bridge Modern Standard Arabic and Classical Arabic. Cost-effective post-training to address hallucinations. |
| **Key Innovation** | Addresses both modern and historical Arabic forms (MSA + Classical) in a single adapted model. |
| **Experiment Details** | Evaluated on Arabic translation, summarization, and dialogue tasks. Qualitative assessment of MSA vs Classical Arabic comprehension. |
| **Conclusion** | Enhanced comprehension of both modern and historical Arabic without sacrificing general capabilities. Demonstrates small-model viability for languages with rich literary heritage. |

---

### 15. Swahili Gemma: Parameter-Efficient Fine-Tuning

| Field | Details |
|-------|---------|
| **Paper** | Swahili Gemma: Parameter-Efficient Fine-Tuning |
| **Venue/Date** | Google Gemma Impact Challenge 2025 / CraneAILabs |
| **Model Scale** | 1B–27B (Gemma 3) |
| **Methodology** | PEFT/LoRA fine-tuning across all model sizes. Flexible instruction-response formatting for Swahili. Gemma 3 1B specifically fine-tuned for English→Swahili translation and conversational AI. |
| **Key Innovation** | Extreme parameter efficiency: 1B model outperforms 4B base model on Swahili through targeted fine-tuning. |
| **Experiment Details** | FLORES-200 English→Swahili translation (BLEU). Compared Gemma 3 1B, 4B, 12B, 27B. Community evaluation on Swahili conversational tasks. |
| **Conclusion** | Swahili Gemma 1B achieves 27.6 BLEU (153% improvement over Gemma 3 4B at 10.9 BLEU), reaching 94% of Gemma 3 27B quality. Shows small models can excel in low-resource languages with proper adaptation. |

---

### 16. Kyara: Traditional Chinese with RAG

| Field | Details |
|-------|---------|
| **Paper** | Kyara: Traditional Chinese with RAG |
| **Venue/Date** | Google Gemma Impact Challenge 2025 |
| **Model Scale** | Gemma variants |
| **Methodology** | Fine-tuning combined with graph-based knowledge retrieval (Kyara RAG). High-quality Traditional Chinese Q&A datasets built using knowledge graph approach. |
| **Key Innovation** | Graph-based RAG enhances culturally contextual response generation in Traditional Chinese. |
| **Experiment Details** | Evaluated on Traditional Chinese Q&A, cultural knowledge, and instruction following. Qualitative assessment of cultural appropriateness. |
| **Conclusion** | RAG + SFT combination enables informed, culturally contextual responses in Traditional Chinese. Demonstrates hybrid approach for languages requiring deep cultural knowledge. |

---

## Summary by Technique

| Technique | Papers | Best For |
|-----------|--------|----------|
| **Multi-stage distillation** | Phi-4-Mini-Reasoning | Math/reasoning in small models |
| **SAE-guided loss** | SASFT | Multilingual code-switching |
| **QLoRA on consumer GPUs** | Medical CoT, TOFU | Resource-constrained fine-tuning |
| **Domain-focused SFT** | Tool Calling | Specialized agentic tasks |
| **Data selection (GRAPE)** | GRAPE | Data efficiency |
| **Diversity-preserving loss** | TOFU | Preventing output collapse |
| **Self-supervised targets** | S3FT | Reducing distribution shift |
| **Balanced corpus + merging** | Tower+, Luth | Language specialization |
| **Entropy gating** | EAFT | Mitigating catastrophic forgetting |
| **Hyperparameter tuning** | SFT Guide | Practical training optimization |
| **SFT + RL recovery** | ReasonXL | Language shift without degradation |
| **LoRA + RAG** | Swedish Gemma, Kyara | Extreme low-resource adaptation |

---

## Validated Recipe for Language Specialization

Based on the papers above, here is a validated end-to-end recipe:

### Phase 1: Data Curation
- **20-30%** target-language data (translated instructions + native content)
- **70-80%** general instruction data (prevents forgetting)
- Use **GRAPE** to select responses closest to base model distribution

### Phase 2: Continued Pretraining (Optional)
- 1-5B tokens of target-language monolingual + parallel text
- Include 1% general instruction data
- **Merge back** to base checkpoint after CPT

### Phase 3: SFT
| Parameter | Value |
|-----------|-------|
| Batch size | 2,048–4,096 |
| Learning rate | **2×10⁻⁵** |
| LR schedule | Constant (no decay needed) |
| Epochs | 2–3 |
| Training mode | Stacked (all data mixed) |
| Fine-tuning | Full FT if VRAM allows; else QLoRA r=16 |
| Loss | Standard CE, or EAFT/TOFU if forgetting is observed |

### Phase 4: Post-Processing
- **Merge** fine-tuned checkpoint with base model (50/50 or 70/30)
- Evaluate on both target-language and general benchmarks
- Target: <3% drop on general capabilities

---

