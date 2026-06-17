# Resume Parser — LLM Fine-Tuning

Fine-tuned **Qwen2.5-1.5B** (QLoRA, 4-bit) to parse free-text resumes into strict JSON.
~37 MB LoRA adapter, trained on a single free Colab T4.

## Result — 100 held-out resumes

| | directly-valid JSON | field accuracy |
|---|---|---|
| Base model | 0% | 82% |
| **Fine-tuned** | **100%** | **97%** |

The win is **format reliability** (no markdown fences, zero post-processing) + **content** (+15 pts).
The base model's JSON was fine *underneath* — it just wrapped it in fences, so 0% was usable as-is.

## How it works

```
gpt-4o-mini → 600 synthetic (resume, JSON) pairs → 500 train / 100 held-out test
→ tokenize + mask the prompt (grade only the JSON, label = -100)
→ QLoRA: frozen 4-bit base + rank-16 LoRA adapter (~1.2% of params trained)
→ evaluate base vs tuned (same model, adapter toggled on/off)
```

Full pipeline + the math, stage by stage: [`docs/finetune.svg`](docs/finetune.svg).
Every line explained in the comments of [`colab.ipynb`](colab.ipynb).



## Stack

Qwen2.5-1.5B · QLoRA / LoRA (PEFT) · 4-bit NF4 (bitsandbytes) · Transformers · masked SFT

## Honest caveat

Trained and tested on **synthetic** resumes from the same generator, so 97% is in-distribution.
It generalizes well within that distribution and strains on structures it never saw
(e.g. career gaps, dual titles at one company) — fixable by widening the data, not more training.

![](docs/finetune.svg)
 