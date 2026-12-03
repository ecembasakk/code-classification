# Multi-Label Vulnerability & Technical Debt Classification (NLBSE'27)

A lightweight, single-model multi-label classifier for the **NLBSE 2027 Code Classification Tool Competition**. Given a source-code function, the model jointly predicts:
- **Vulnerable:** Whether the function contains a known security weakness.
- **MAT (SATD):** Whether the function's comments contain Self-Admitted Technical Debt.

Because the competition scores submissions on **F1 (60%)**, **inference runtime (20%)**, and **GFLOPS (20%)** on a Google Colab T4 GPU, the goal is to outperform the 12-layer CodeBERT baseline in F1 while significantly cutting latency and compute.

## Dataset & EDA
Dataset: [`NLBSE/nlbse27-code-comment-classification`](https://huggingface.co/datasets/NLBSE/nlbse27-code-comment-classification) (derived from MADE-WIC).
- **Splits:** 214,586 train / 30,655 public test (stratified 90/10 train/val split used for model selection and threshold tuning; test set kept strictly untouched).
- **Class Imbalance:** `Vulnerable=1` is **32.79%**, while `MAT=1` is only **1.65%**.
- **Length Distribution (Train):** 50th percentile = 34 words, 90th = 105 words, 95th = 130 words, 99th = 173 words.

## Approach
1. **Comment-First Preprocessing:** Extracted `//` and `/* */` comments via regex, capped at 300 characters, and prepended them (`COMMENTS: ... \n CODE: ...`) so SATD signals are never lost to truncation while preserving code context.
2. **Lightweight Code-Pretrained Backbone:** Replaced the 12-layer CodeBERT baseline with 6-layer **`huggingface/CodeBERTa-small-v1`** (`max_length=384` + dynamic batch padding) to retain code semantics at roughly half the compute.
3. **Imbalance Handling & Threshold Tuning:** Trained for 3 epochs with `BCEWithLogitsLoss(pos_weight=[1.5, 5.0])`, AdamW (`lr=3e-5`), linear warmup (6%), and FP16 mixed precision. Decision thresholds were tuned exclusively on the validation split (`Vulnerable: 0.58`, `MAT: 0.78`).

## Results (Public Test Set, Google Colab T4 GPU)

| Model | Layers | Max Len | Vulnerable F1 | MAT F1 | Avg F1 | Inference Time | Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Official Baseline (CodeBERT) | 12 | 512 | **0.9390** | 0.8814 | 0.9102 | 222.08s | 138.0 samples/s |
| DistilRoBERTa (English-only) | 6 | 256 | 0.8582 | **0.9308** | 0.8945 | — | — |
| **CodeBERTa-small-v1 (Ours)** | **6** | **384** | 0.9281 | 0.9193 | **0.9237** | **104.65s** | **292.9 samples/s** |

*Both the official baseline and our final model were evaluated under identical conditions (`batch_size=64`, FP16, T4 GPU).*

### Key Takeaways
- Switching from an English-pretrained model (`distilroberta-base`) to a code-pretrained 6-layer model (`CodeBERTa-small-v1`) lifted **Vulnerable F1** from `0.8582` to `0.9281`.
- Comment-first preprocessing improved **MAT F1** over the official baseline by **+3.79 points** (`0.8814` → `0.9193`).
- Overall, the model beats the official baseline by **+1.35 Avg F1** while running **2.12x faster**.

## Usage
1. Open `notebooks/code_classification.ipynb` in Google Colab with a **T4 GPU** runtime.
2. Install dependencies (`pip install -r requirements.txt`).
3. Run cells sequentially to reproduce EDA, baseline evaluation, training, threshold tuning, and final test evaluation.
