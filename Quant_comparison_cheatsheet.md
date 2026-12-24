# LLM Quantization Methods: Complete Cheat Sheet

A quick-reference guide to the six major post-training quantization techniques, from 8-bit compute (`W8A8`) down to 2-bit weights and 4-bit activations (`W4A4`).

---

## At-a-Glance Comparison

| Method | Typical Scheme | Quantizes Activations? | Main Problem Solved | Core Trick | Key Trade-off |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GPTQ** | `W4A16` | **No** | Plain rounding error at 4 bits | Column-by-column **Hessian error compensation** | Slower quantization; depends on calibration data correlations |
| **AWQ** | `W4A16` | **No** | Salient (~1%) weight channels | **Scale up** important weights before rounding | Need to tune exponent $\alpha$ so normal weights aren't crushed |
| **SmoothQuant** | `W8A8` | **Yes** (INT8) | Activation outlier spikes | **Push spikes** from activations into weights | Primarily targets 8-bit; struggles at 4-bit activations |
| **QuaRot / SpinQuant** | `W4A4` / low-bit | **Yes** | Extreme outliers across dimensions | **Orthogonal rotation** ($R$) to smear spikes evenly | Extra rotation ops (mostly fusible); SpinQuant trains $R$ |
| **QuIP# / AQLM** | `~2-bit W` | Usually **No** | 2-bit scalar grid collapse (only 4 levels) | **Codebooks / vector quantization** for weight groups | Slow quantization; complex GPU decoding kernels |
| **ZeroQuant-V2** | `W4`/`W8` + dynamic `A` | **Yes** (per-token) | Leftover quantization error | Fine-grained groups + **low-rank SVD patch** ($W_q + AB$) | Small extra memory/compute for $A$ and $B$ matrices |

---

## 1. GPTQ (Weight-Only, `W4A16`)

* **One-liner:** *"After I round weight #1 badly, I'll bend weight #2 to hide the mistake."*
* **How it works:**
  1. Passes calibration data $X$ through each layer to build the approximate Hessian ($H = 2X^TX$), measuring input importance and correlations.
  2. Computes the **upper-triangular Cholesky factor** (`Hinv`) of $H^{-1}$ so errors are only pushed forward into unquantized columns (never back into frozen ones).
  3. Loops left-to-right: quantizes column $i$, computes the scaled rounding error, and adjusts all remaining columns ($i+1 \dots n-1$).
* **When it shines:** Correlated activations where output error ($XW^T - X\hat{W}^T$) matters more than matching raw weights. If inputs are independent, it gracefully falls back to plain rounding.

---

## 2. AWQ — Activation-aware Weight Quantization (Weight-Only, `W4A16`)

* **One-liner:** *"Before I round anything, I'll zoom in on the most important weights so they don't get rounded badly."*
* **Common misconception:** AWQ does **not** quantize activations. It only *looks at* activation magnitudes to find the top ~1% most important ("salient") weight channels.
* **How it works:**
  1. Uses calibration data to measure average activation magnitude per channel ($s_X$).
  2. Applies the lossless identity $(x \cdot w) = (x / s) \cdot (s \cdot w)$ with $s = s_X^\alpha$ ($\alpha \in [0, 1]$).
  3. Scaling salient weights **up** gives them more precision on the 4-bit grid; the $1/s$ division is fused into the previous layer at zero runtime cost.
* **When it shines:** Fast quantization, low calibration overfitting, and strong instruction-following quality in `W4A16`.

---

## 3. SmoothQuant (Weights + Activations, `W8A8`)

* **One-liner:** *"Activations are too spiky for INT8, so I'll push some of that difficulty into the weights so both fit cleanly."*
* **How it differs from AWQ:** Both use $(x / s) \cdot (s \cdot w)$, **but for opposite goals**:
  * **AWQ** keeps activations FP16 and scales weights **up** to protect salient channels at 4-bit.
  * **SmoothQuant** shrinks activation spikes **down** and grows weights slightly so **both** quantize smoothly to INT8 for fast integer Tensor Core math.
* **When it shines:** Compute-bound workloads (like long prompt prefill) where true INT8×INT8 matrix multiplication speeds up inference.

---

## 4. QuaRot & SpinQuant (Outlier Rotation, `W4A4` / Low-Bit)

* **One-liner:** *"Put the outlier spike through a blender so it smears evenly across every dimension."*
* **How it works:** Multiplies both inputs $X$ and weights $W$ by an orthogonal rotation matrix $R$ ($RR^T = I$), leaving outputs mathematically unchanged:
  $$(XR)(WR)^T = X(RR^T)W^T = XW^T$$
  * **QuaRot:** Uses fixed random **Hadamard matrices** (only $+1$ and $-1$, super fast to apply).
  * **SpinQuant:** **Learns** the optimal rotation matrix $R$ on calibration data.
* **When it shines:** Pushing **both** weights and activations down to 4 bits without extreme outlier spikes crushing the quantization grid.

---

## 5. QuIP# & AQLM (Vector Quantization, ~2-Bit Weights)

* **One-liner:** *"Instead of rounding weights one-by-one into 4 levels, look up the best-matching multi-weight pattern from a paint palette (codebook)."*
* **How it works:** Groups weights (e.g., 4 at a time) into tiny vectors and replaces each group with the nearest entry from a learned **codebook** (vector quantization).
  * Example: A codebook of `k=16` entries for groups of `dim=4` weights gives $\frac{\log_2(16)}{4} = \mathbf{1\text{ bit per weight}}$.
* **When it shines:** Extreme ~2-bit compression where scalar rounding completely collapses.
* **Trade-off:** Slow to quantize and needs specialized GPU decoding kernels.

---

## 6. ZeroQuant & ZeroQuant-V2 (Group Quantization + Low-Rank Patch)

* **One-liner:** *"Compress with fine-grained groups, then save a tiny SVD patch for the biggest leftover error."*
* **How it works:**
  1. Uses fine-grained group quantization for weights + per-token dynamic quantization for activations.
  2. **ZeroQuant-V2** computes the leftover error matrix ($E = W - W_q$) and runs SVD to keep only the top $r$ directions as two tiny matrices $A$ and $B$:
     $$W \approx W_q + AB$$
* **When it shines:** Recovering lost accuracy with very little extra memory overhead compared to the full weight matrix.

---

## Quick Decision Guide

* **Need 4× smaller VRAM for GPU serving?** Use **AWQ** (generally less overfitting) or **GPTQ** (`W4A16`).
* **Need faster INT8 Tensor Core compute?** Use **SmoothQuant** (`W8A8`).
* **Need 4-bit activations (`W4A4`)?** Use **QuaRot** or **SpinQuant**.
* **Need extreme ~2-bit weights?** Use **QuIP#** or **AQLM**.
* **Still losing accuracy after group quantization?** Add a low-rank SVD patch (**ZeroQuant-V2**).