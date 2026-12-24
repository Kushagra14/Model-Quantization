# Model Quantization: A Complete Guide

## Table of Contents
1. [What Quantization Is and Why It Exists](#1-what-quantization-is-and-why-it-exists)
2. [Number Formats](#2-number-formats)
3. [The Core Mathematics](#3-the-core-mathematics)
4. [Granularity](#4-granularity)
5. [What Gets Quantized](#5-what-gets-quantized)
6. [When Quantization Happens](#6-when-quantization-happens)
7. [Methods for LLMs](#7-methods-for-llms)
   - [LLM.int8()](#llmint8)
   - [SmoothQuant](#smoothquant)
   - [GPTQ](#gptq)
   - [AWQ (Activation-aware Weight Quantization)](#awq-activation-aware-weight-quantization)
   - [GPTQ vs. AWQ vs. SmoothQuant](#gptq-vs-awq-vs-smoothquant-side-by-side-comparison)
   - [QuaRot and SpinQuant](#quarot-and-spinquant)
   - [QuIP# and AQLM](#quip-and-aqlm-vector-quantization--codebooks-for-2-bit-weights)
   - [ZeroQuant and ZeroQuant-V2](#zeroquant-and-zeroquant-v2)
8. [Quantization for Training and Fine-Tuning](#8-quantization-for-training-and-fine-tuning)
9. [Newer Formats and Extreme Low Bit](#9-newer-formats-and-extreme-low-bit)
10. [Tools and File Formats](#10-tools-and-file-formats)
11. [Evaluating a Quantized Model](#11-evaluating-a-quantized-model)
12. [Choosing a Method](#12-choosing-a-method)
13. [Glossary](#13-glossary)
14. [Further Reading](#14-further-reading)

---

## 1. What Quantization Is and Why It Exists

Quantization means representing a model’s numbers with fewer bits than they were trained in. A weight stored as a 16-bit float might become an 8-bit or 4-bit value. The model’s architecture stays the same; only the precision of its numbers changes.

Three problems motivate it:

- **Memory capacity.** A 70B-parameter model needs about 140 GB in FP16 for weights alone. At 4 bits it needs about 35–40 GB, including scales and other metadata.
- **Memory bandwidth.** In LLM decoding, every new token requires reading all the weights. Fewer bytes to read means faster generation.
- **Compute and energy.** Low-precision arithmetic units are smaller and cheaper, so hardware can do more operations per second when it supports the format.

The price is rounding error. Nearly every method in this guide is a different way of controlling that error.

### The Types at a Glance

Quantization methods are not one list of alternatives. Each method is a combination of independent choices, and every choice below answers a different question.

| Question | Types | Section |
| --- | --- | --- |
| How are numbers stored? | BF16, FP16, FP8, INT8, INT4, NF4, MX, binary, ternary | 2, 9 |
| How are levels spaced? | Uniform, non-uniform, vector (codebook) | 3 |
| Where is zero? | Symmetric, asymmetric | 3 |
| How many values share a scale? | Per-tensor, per-channel, per-group | 4 |
| What is quantized? | Weights, activations, KV cache, gradients | 5 |
| When is it done? | Dynamic PTQ, static PTQ, QAT | 6 |

For example, a typical AWQ model is uniform, per-group, weight-only, post-training 4-bit quantization.

> **About the code:** The PyTorch snippets are small teaching versions that show the mechanism, not production kernels. They share the imports and helpers from Section 3, so run them in order. Snippets that use external libraries are marked as such; they were not run here, and their APIs change between releases.

---

## 2. Number Formats

### Floating Point

A float has a sign bit, exponent bits (which set the range) and mantissa bits (which set the precision). Floats space values densely near zero and sparsely far from it.

| Format | Sign / Exponent / Mantissa | Notes |
| --- | --- | --- |
| FP32 | 1 / 8 / 23 | The traditional training baseline |
| FP16 | 1 / 5 / 10 | Half the size, but a narrow range that can overflow or underflow |
| BF16 | 1 / 8 / 7 | Same range as FP32, less precision; common for LLM training |
| FP8 E4M3 | 1 / 4 / 3 | More precision; typically weights and activations |
| FP8 E5M2 | 1 / 5 / 2 | More range; often used for gradients |

### Integers

INT8 and INT4 have evenly spaced levels: 256 and 16 respectively. They are cheap to compute with but handle a wide spread of values poorly.

### Code: Number Formats

```python
import torch

for dt in (torch.float32, torch.float16, torch.bfloat16):
    f = torch.finfo(dt); print(dt, f.max, f.eps)   # range vs precision

v = torch.tensor([0.001, 1.0, 100.0, 70000.0])
print(v.to(torch.float16))     # 70000 overflows to inf
print(v.to(torch.bfloat16))    # fits, but less precise

def fp8_roundtrip(x):          # FP8 E4M3 with a per-row scale
    fmax = torch.finfo(torch.float8_e4m3fn).max
    s = x.abs().amax(-1, keepdim=True).clamp(min=1e-8) / fmax
    return (x / s).to(torch.float8_e4m3fn).float() * s

print(fp8_roundtrip(torch.randn(2, 4)))
```

---

## 3. The Core Mathematics

Affine integer quantization maps a float range onto integers using a **scale** $s$ and a **zero point** $z$:

$$q = \text{clamp}(\text{round}(x / s) + z, q_{\min}, q_{\max})$$
$$x' = (q - z) \cdot s$$

For a range from $x_{\min}$ to $x_{\max}$, $s = (x_{\max} - x_{\min}) / (q_{\max} - q_{\min})$.

### Worked Example

Map the range $-2$ to $6$ onto unsigned 8-bit integers ($0$ to $255$). The scale is $8 / 255 \approx 0.0314$ and the zero point is $64$. The value $1.0$ becomes $96$, which decodes to about $1.004$. The difference, $0.004$, is the rounding error. Inside the range it is at most about half the scale.

### Symmetric vs. Asymmetric

- **Symmetric** quantization fixes $z = 0$ and uses a range centred on zero. It makes matrix multiplication cheaper and suits weights, which are usually centred on zero.
- **Asymmetric** quantization uses a non-zero $z$. It avoids wasting levels on skewed data such as the output of ReLU.

### Two Sources of Error

- **Rounding error** comes from snapping to the nearest level.
- **Clipping error** comes from values that fall outside the range.

A wider range reduces clipping but makes each step coarser, so choosing the range is a trade-off.

### The Outlier Problem

Suppose most values lie between $-1$ and $1$ but one is $100$. A symmetric INT8 scale becomes $100 / 127 \approx 0.79$, so the ordinary values collapse into only about three levels. LLM activations tend to have large, persistent outliers in a few channels, which is why many methods below exist.

### Code: Symmetric and Asymmetric Quantization

These helpers are used throughout the rest of the guide. `fake_quant` quantizes and immediately dequantizes, so you can measure the error in ordinary float math.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def qparams(x, bits=8, symmetric=True, dim=None):
    """dim=None: one scale per tensor. Otherwise reduce over `dim`."""
    dims = tuple(range(x.ndim)) if dim is None else dim
    lo, hi = x.amin(dims, keepdim=True), x.amax(dims, keepdim=True)
    if symmetric:
        qmin, qmax = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
        scale = torch.maximum(lo.abs(), hi.abs()) / qmax
        zero = torch.zeros_like(scale)
    else:
        qmin, qmax = 0, 2 ** bits - 1
        lo, hi = lo.clamp(max=0), hi.clamp(min=0)   # keep 0.0 exact
        scale = (hi - lo) / (qmax - qmin)
    scale = scale.clamp(min=1e-8)
    if not symmetric:
        zero = (qmin - lo / scale).round()
    return scale, zero, qmin, qmax

def quantize(x, scale, zero, qmin, qmax):
    return (x / scale + zero).round().clamp(qmin, qmax)

def dequantize(q, scale, zero):
    return (q - zero) * scale

def fake_quant(x, bits=8, symmetric=True, dim=None):
    s, z, lo, hi = qparams(x, bits, symmetric, dim)
    return dequantize(quantize(x, s, z, lo, hi), s, z)

x = torch.relu(torch.randn(1000))        # skewed: no negatives
for sym in (True, False):
    print(sym, (x - fake_quant(x, 8, sym)).abs().mean().item())
```

On this ReLU-like data the asymmetric version has about half the error, because symmetric quantization wastes half its levels on negative values that never occur.

### Uniform, Non-Uniform, and Vector Quantization

- **Uniform** quantization spaces levels evenly. Hardware likes it because integer arithmetic works directly on the codes. Its defect is that weights cluster near zero, yet rare large values get just as many levels per unit of range.
- **Non-uniform** quantization places more levels where values are dense. NF4 and logarithmic schemes are examples. It lowers average error, but codes usually need a lookup table to decode before any math.
- **Vector** quantization encodes a group of values as one index into a codebook (Section 7, QuIP# and AQLM).

```python
def codebook_quant(w, bits=4, iters=30):
    """Non-uniform: k-means moves levels to where the values are dense."""
    v = w.flatten()
    n = 2 ** bits
    levels = torch.quantile(v, (torch.arange(n) + 0.5) / n)
    for _ in range(iters):
        idx = (v[:, None] - levels).abs().argmin(1)
        for j in range(n):
            if (idx == j).any():
                levels[j] = v[idx == j].mean()
    idx = (v[:, None] - levels).abs().argmin(1)
    return levels[idx].reshape(w.shape)

w = torch.randn(4096)
print("uniform    ", (w - fake_quant(w, 4)).pow(2).mean().item())
print("non-uniform", (w - codebook_quant(w)).pow(2).mean().item())
```

In a test run the mean squared error fell from about $0.041$ to $0.011$.

---

### NF4 Explained

- **The problem.** A 4-bit code gives only 16 levels. Evenly spaced INT4 levels spend many of them on large values that rarely occur, while most weights crowd around zero.
- **The idea.** NF4 (NormalFloat 4) assumes weights are roughly normally distributed. It places its 16 levels at quantiles of a normal distribution, so levels are dense near zero and sparse at the tails. The levels are fixed, scaled to the range $-1$ to $1$, and include an exact zero:

```text
-1.000 -0.696 -0.525 -0.395 -0.284 -0.185 -0.091  0.000
 0.080  0.161  0.246  0.338  0.441  0.563  0.723  1.000
```

- **Steps.** Split the weights into small blocks (typically 64). Store one scale per block, the largest absolute value. Divide by the scale, pick the nearest level and store its 4-bit index. To decode, look up the level and multiply by the scale.
- **Example** with weights `[2.0, -1.3, 0.5, 0.11, -0.04]`, so the scale is `2.0`:

| Weight | Weight / Scale | Code (0–15) | Decoded |
| --- | --- | --- | --- |
| 2.0 | 1.000 | 15 | 2.000 |
| −1.3 | −0.650 | 1 | −1.392 |
| 0.5 | 0.250 | 10 | 0.492 |
| 0.11 | 0.055 | 8 | 0.159 |
| −0.04 | −0.020 | 7 | 0.000 |

One small example does not show every weight improving. The benefit is lower average error over many normally distributed weights.

#### NF4 Step by Step

Think of NF4 as a ruler with only 16 marks. Each weight is moved to its nearest mark, and you remember only the mark’s number.

| Code | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mark | −1.000 | −0.696 | −0.525 | −0.395 | −0.284 | −0.185 | −0.091 | 0.000 |

| Code | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mark | 0.080 | 0.161 | 0.246 | 0.338 | 0.441 | 0.563 | 0.723 | 1.000 |

We follow one weight, **−1.3**, from the list `[2.0, -1.3, 0.5, 0.11, -0.04]`:

1. **Find the scale.** Take the largest size in the list, ignoring signs. That is `2.0`. We need this because the ruler only reaches from $-1$ to $1$.
2. **Shrink the weight onto the ruler.** Divide by the scale: $-1.3 \div 2.0 = -0.65$.
3. **Find the nearest mark.** $-0.65$ lies between $-0.696$ and $-0.525$. It is $0.046$ from the first and $0.125$ from the second, so $-0.696$ wins.
4. **Store the mark’s number.** $-0.696$ is code `1`, which is `0001` in 4 bits. This is all that is saved for this weight.
5. **Read it back.** Code `1` means $-0.696$. Multiply by the scale: $-0.696 \times 2.0 = -1.392$.
6. **Measure the error.** The original was $-1.3$ and we got $-1.392$, so the error is $0.092$.

The other weights follow the same steps. The scale is stored once and shared, while each weight costs only 4 bits.

```python
NF4 = torch.tensor([-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
                    0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0])

def nf4(w):
    scale = w.abs().max()                               # one scale per block
    codes = (w[:, None] / scale - NF4).abs().argmin(1)  # 4-bit index
    return codes, NF4[codes] * scale

print(nf4(torch.tensor([2.0, -1.3, 0.5, 0.11, -0.04])))
```

---

### Logarithmic Quantization Explained

- **The problem.** Uniform levels have the same absolute step everywhere, so small values suffer large relative error. Multiplications also cost hardware area.
- **The idea.** Store the sign and a rounded power of two: $x \approx \text{sign} \times \text{scale} \times 2^{-k}$. With 4 bits, 1 bit is the sign and 3 bits hold $k$ from 0 to 7. Multiplying by a power of two can be done with a bit shift on integers.
- **Example** with the same weights and scale `2.0`, where $k = \text{round}(-\log_2(|w| / \text{scale}))$, limited to 0–7:

| Weight | $-\log_2$ of ratio | $k$ | Decoded |
| --- | --- | --- | --- |
| 2.0 | 0.00 | 0 | 2.000 |
| −1.3 | 0.62 | 1 | −1.000 |
| 0.5 | 2.00 | 2 | 0.500 |
| 0.11 | 4.18 | 4 | 0.125 |
| −0.04 | 5.64 | 6 | −0.031 |

Small values survive far better than under NF4. Large values are coarse: $-1.3$ became $-1.0$, because nothing lies between $1.0$ and $2.0$. This simple version also has no exact zero.

#### Logarithmic Quantization Step by Step

Here the ruler’s marks are made by halving: each mark is half of the one before. You remember only the sign and how many times you halved.

| $k$ (halvings) | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mark = $2^{-k}$ | 1 | 0.5 | 0.25 | 0.125 | 0.0625 | 0.0313 | 0.0156 | 0.0078 |

We follow the same weight, **−1.3**, with scale `2.0`:

1. **Save the sign.** $-1.3$ is negative, so the sign bit records minus. Continue with $1.3$.
2. **Shrink onto the ruler.** $1.3 \div 2.0 = 0.65$.
3. **Ask how many halvings give 0.65.** That is $-\log_2(0.65) \approx 0.62$. It lies between 0 halvings (mark `1`) and 1 halving (mark `0.5`).
4. **Round it.** $0.62$ rounds to $k = 1$.
5. **Store 4 bits.** One bit for the minus sign and three bits for $k = 1$, which is `001`.
6. **Read it back.** $-(2^{-1}) \times 2.0 = -0.5 \times 2.0 = -1.0$.
7. **Measure the error.** The original was $-1.3$ and we got $-1.0$, so the error is $0.3$.

Now try a small weight, **0.11**. The ratio is $0.055$, the number of halvings is $4.18$, so $k = 4$. It decodes to $0.0625 \times 2.0 = 0.125$, an error of only $0.015$.

That contrast is the key point. Marks are crowded near zero and far apart near the top, so small weights are stored well and large ones roughly.

```python
def log2_quant(w, bits=4):
    scale = w.abs().max()
    max_shift = 2 ** (bits - 1) - 1          # 1 sign bit, 3 exponent bits
    a = (w.abs() / scale).clamp(min=1e-12)
    k = (-torch.log2(a)).round().clamp(0, max_shift)
    return w.sign(), k.int(), w.sign() * scale * 2.0 ** (-k)

print(log2_quant(torch.tensor([2.0, -1.3, 0.5, 0.11, -0.04])))
```

---

## 4. Granularity

Granularity is the number of values that share one scale.

| Granularity | One Scale Per | Trade-off |
| --- | --- | --- |
| Per-tensor | Whole tensor | Cheapest, but one outlier damages everything |
| Per-channel | Row or column | Contains outliers to their channel |
| Group or block | 32–128 values | More accurate, with more metadata and overhead |

For example, 4-bit weights with a 16-bit scale per group of 128 cost about $4 + 16/128 = 4.125$ bits per weight.

### Bits per Weight, Step by Step

A 4-bit code on its own cannot be turned back into a number. You also need the **scale**, which says how big one step is. That scale takes memory too.

Instead of giving every weight its own scale, 128 weights share one. Think of 128 people splitting one bill:

1. **Cost of the codes.** 128 weights $\times$ 4 bits = 512 bits.
2. **Cost of the shared scale.** One 16-bit number = 16 bits.
3. **Total for the group.** 512 + 16 = 528 bits.
4. **Average per weight.** $528 \div 128 = 4.125$ bits.

So each weight really costs a little more than 4 bits. The extra $0.125$ bit is its share of the scale.

Smaller groups fit the values better but share the bill among fewer weights:

| Weights per Scale | Bits per Weight |
| --- | --- |
| 128 | $4 + 16/128 = 4.125$ |
| 64 | $4 + 16/64 = 4.25$ |
| 32 | $4 + 16/32 = 4.5$ |

This counts one scale per group. Asymmetric schemes also store a zero point, which adds a little more.

### Each Granularity in Detail

- **Per-tensor** stores a single scale, so the hardware can rescale a whole matrix product with one multiply. It suits activations in fast kernels. It fails when channels have very different ranges.
- **Per-channel** gives each output row of a weight matrix its own scale. A large value now harms only its own row, at almost no extra cost. It is the usual choice for INT8 weights.
- **Per-group** splits each row into blocks of, say, 128. It is needed at 4 bits, where 16 levels cannot cover a whole row well. Smaller groups are more accurate but store more scales and complicate kernels.

```python
def group_fake_quant(w, bits=4, group=128):
    # w: [out_features, in_features]; in_features divisible by group
    g = w.reshape(w.shape[0], -1, group)
    return fake_quant(g, bits, dim=-1).reshape(w.shape)

W = torch.randn(64, 512)
W[0, 0] = 50.0                                      # one outlier
for name, Wq in [("per-tensor ", fake_quant(W, 4)),
                 ("per-channel", fake_quant(W, 4, dim=1)),
                 ("per-group  ", group_fake_quant(W, 4, 128))]:
    print(name, (W - Wq)[1:].abs().mean().item())   # error on clean rows
```

The clean rows show roughly $0.79$ error per-tensor, $0.11$ per-channel and $0.10$ per-group.

---

## 5. What Gets Quantized

- **Weights only.** Written as `W4A16`: 4-bit weights, 16-bit activations. Weights are dequantized just before the arithmetic. This helps memory-bound decoding most.
- **Weights and activations.** Written as `W8A8` or similar. The arithmetic itself runs in low precision, which helps compute-bound work such as prefill and large batches. Activations are the harder part.
- **KV cache.** Stored keys and values grow with context length and batch size. Quantizing them lets a server hold longer or more concurrent requests.
- **Gradients and optimizer states.** Used to cut memory or communication during training.

### Each Target in Detail

- **Weight-only** works because weights are fixed and known in advance, so they can be compressed carefully offline. It does not reduce the amount of floating-point math.
- **Weight and activation** quantization lets the matrix multiply itself run in INT8 or FP8. The difficulty is that activations change with every input and often contain outliers.
- **KV cache** quantization targets memory that grows during serving. Errors can accumulate over long contexts, so it is usually kept at 8 bits or so.

```python
def linear_w4a16(x, W):          # weight-only: math stays in float
    return F.linear(x, group_fake_quant(W, 4, 128))

def linear_w8a8(x, W):           # weights and activations
    return F.linear(fake_quant(x, 8, dim=-1), fake_quant(W, 8, dim=1))

class QuantKVCache:
    """Stores keys or values as INT8, one scale per token and head."""
    def __init__(self):
        self.q, self.s = [], []
    def append(self, kv):        # [batch, heads, new_tokens, head_dim]
        s, z, lo, hi = qparams(kv, 8, True, dim=-1)
        self.q.append(quantize(kv, s, z, lo, hi).to(torch.int8))
        self.s.append(s)
    def get(self):
        return torch.cat(self.q, 2).float() * torch.cat(self.s, 2)

x = torch.randn(4, 512); W = torch.randn(64, 512)
print(F.mse_loss(linear_w4a16(x, W), F.linear(x, W)).item(),
      F.mse_loss(linear_w8a8(x, W), F.linear(x, W)).item())
```

---

## 6. When Quantization Happens

### Post-Training Dynamic Quantization

Weights are converted ahead of time and activation ranges are measured at runtime. It needs no calibration data, but measuring ranges adds overhead.

### Post-Training Static Quantization

A small calibration set is run through the model to fix activation ranges in advance. This removes the runtime overhead. Its weakness is that real inputs unlike the calibration data can be clipped badly.

Common ways to choose a range are min–max (simple, sensitive to outliers), percentile clipping (ignores the extremes) and minimising KL divergence or mean squared error.

### Quantization-Aware Training (QAT)

Post-training methods cannot change a model that was never prepared for rounding, and accuracy can drop sharply at low bit widths. QAT inserts “fake quantization” (quantize then immediately dequantize) into the forward pass, so the model learns weights that survive rounding.

Rounding has a zero gradient almost everywhere, which would stop learning. The **straight-through estimator** fixes this by treating rounding as the identity function during the backward pass. QAT usually recovers more accuracy than post-training methods but costs training compute and data.

#### QAT in Plain Words

**Why it is needed.** Normal training assumes weights can take any value. Quantizing afterwards moves every weight to the nearest allowed value, and the model never had a chance to adjust. It is like tailoring a suit and then being told only three sizes exist.

**Example.** A tiny model computes $\text{output} = w_1 x + w_2 x$. For $x = 1$ the target is $1.5$. Allowed weight values are steps of $0.5$.

| Approach | $w_1$ | $w_2$ | Output | Error |
| --- | --- | --- | --- | --- |
| Normal training | 0.74 | 0.74 | 1.48 | 0.02 |
| Then round each weight | 0.5 | 0.5 | 1.00 | 0.50 |
| Train knowing about rounding | 0.5 | 1.0 | 1.50 | 0.00 |

Both weights rounded down, so the errors added up. A model that sees rounding during training can let one weight go down and the other up.

**How one training step works.** QAT keeps a precise weight and uses a rounded copy of it for the prediction. Take one weight $w = 0.7$, input $x = 2$, target $1.6$:

1. **Round for the forward pass.** $0.7$ becomes $0.5$.
2. **Predict.** $0.5 \times 2 = 1.0$.
3. **Measure the loss.** $(1.0 - 1.6)^2 = 0.36$.
4. **Compute the gradient.** Pretend rounding changed nothing (the straight-through estimator). The gradient is $2 \times (1.0 - 1.6) \times 2 = -2.4$.
5. **Update the precise weight.** With learning rate $0.1$, $w = 0.7 - 0.1 \times (-2.4) = 0.94$.
6. **Next forward pass.** $0.94$ rounds to $1.0$, the output is $2.0$ and the loss falls to $0.16$.

**Why keep a precise copy?** Because a small change is lost if you round it straight away.

Think of savings, where you may only **show** amounts in steps of ₹10, rounded to the nearest step. You add ₹3 each day.

- **If you remember only the rounded amount:** you start at 0, add 3, and 3 rounds back to 0. Tomorrow is the same. You save forever and still have 0.
- **If you also remember the real total:**

| Day | Real Total (Precise Weight) | Shown (Rounded Weight) |
| --- | --- | --- |
| 1 | ₹3 | ₹0 |
| 2 | ₹6 | ₹10 |
| 3 | ₹9 | ₹10 |

On day 2 the small additions have built up enough to change what is shown.

In QAT, the daily ₹3 is one small training update, the real total is the precise weight, and the shown amount is the rounded weight the model uses to predict.

**When to use it.** Try post-training quantization first because it is cheaper. Use QAT when its accuracy is not good enough.

### Code: Dynamic and Static Quantization

```python
def dynamic_linear(x, W):        # activation range found on every call
    return F.linear(fake_quant(x, 8, False), fake_quant(W, 8, dim=1))

class Calibrator:                # static: range fixed before serving
    def __init__(self, pct=0.999):
        self.pct, self.maxes = pct, []
    def observe(self, x):
        self.maxes.append(torch.quantile(x.abs().flatten(), self.pct))
    def scale(self):
        return torch.stack(self.maxes).mean() / 127

cal = Calibrator()
for _ in range(32):              # use real, representative data
    cal.observe(torch.randn(8, 512))
s_act = cal.scale()

def static_linear(x, W):
    xq = (x / s_act).round().clamp(-128, 127) * s_act
    return F.linear(xq, fake_quant(W, 8, dim=1))
```

With the `torchao` library, dynamic INT8 is a single call (not run here):

```python
from torchao.quantization import quantize_, Int8DynamicActivationInt8WeightConfig
quantize_(model, Int8DynamicActivationInt8WeightConfig())
```

### Code: Quantization-Aware Training

```python
def ste_quant(x, bits=8, dim=None):
    # forward: quantized value; backward: gradient of identity
    return x + (fake_quant(x, bits, dim=dim) - x).detach()

class QATLinear(nn.Linear):
    def forward(self, x):
        return F.linear(ste_quant(x, 8, dim=-1),
                        ste_quant(self.weight, 4, dim=1), self.bias)

layer = QATLinear(32, 8); target = torch.randn(32, 8)
opt = torch.optim.Adam(layer.parameters(), lr=1e-2)
for step in range(300):
    inp = torch.randn(64, 32)
    loss = F.mse_loss(layer(inp), inp @ target)
    opt.zero_grad(); loss.backward(); opt.step()
```

#### What `ste_quant` Does

`ste_quant` is used when the model makes a **prediction** (the forward pass). It does a quick quantize and dequantize, so the model predicts with the rounded value.

What we **store and update** is the actual full-precision weight (`self.weight`), not the rounded one:

1. **Read the actual weight**, for example `0.70`.
2. **Quantize and dequantize it.** With steps of `0.5`, it becomes `0.5`.
3. **Predict** using `0.5`.
4. **Update the actual weight.** The training update is added to `0.70`, not to `0.5`.
5. **Repeat.** Once the actual weight passes `0.75`, the rounded value changes from `0.5` to `1.0`.

The rounded copy is made fresh on every forward pass and then thrown away.

The line `x + (fake_quant(x) - x).detach()` handles the two directions. Going forward, the two `x` terms cancel and leave the rounded value. Going backward, the detached part is ignored, so the gradient passes to the actual value as if no rounding happened.

In this code, the inputs are rounded in the same way (8-bit) and the weights at 4-bit. After training, the weights are quantized one final time for deployment.

---

## 7. Methods for LLMs

Each method is described by the problem it addresses and how it addresses it.

### LLM.int8()

- **Problem:** A few activation outlier dimensions ruin plain INT8 in large models.
- **Idea:** Split the computation. Outlier dimensions are multiplied in FP16 and everything else in INT8.
- **Limitation:** The mixed path adds overhead and can be slower than FP16.

```python
def llm_int8_linear(x, W, threshold=6.0):
    outlier = (x.abs() > threshold).any(dim=0)        # feature columns
    xi, Wi = x[:, ~outlier], W[:, ~outlier]
    out = F.linear(fake_quant(xi, 8, dim=-1), fake_quant(Wi, 8, dim=1))
    if outlier.any():
        out = out + x[:, outlier] @ W[:, outlier].T   # full precision
    return out

x = torch.randn(16, 512); x[:, 7] *= 60               # outlier channel
ref = F.linear(x, W)
print("plain", F.mse_loss(linear_w8a8(x, W), ref).item())
print("mixed", F.mse_loss(llm_int8_linear(x, W), ref).item())
```

Real model, using Transformers and bitsandbytes (not run here):

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
cfg = BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0)
model = AutoModelForCausalLM.from_pretrained(
    model_id, quantization_config=cfg, device_map="auto")
```

---

### SmoothQuant

- **Problem:** Activations are hard to quantize while weights are easy, and special outlier paths are slow.
- **Idea:** Divide each activation channel by a factor and multiply the matching weights by it. The product is mathematically unchanged, but the difficulty is shared between the two, so both can be INT8. The scaling can usually be folded into earlier layers.

#### SmoothQuant Step by Step

**Why it is needed.** A layer multiplies inputs (activations) by weights. INT8 gives only 127 positive steps. If one input channel is around 1 and another around 100, the large one sets the step size and the small one is badly rounded.

**The trick.** Make the big input smaller and its weight bigger by the same amount: $(100 \div 100) \times (0.01 \times 100)$ gives the same product as $100 \times 0.01$.

**Example.** Inputs are `[1, 100]` and weights are `[2, 0.01]`. The true output is $1 \times 2 + 100 \times 0.01 = \mathbf{3}$.

**Without SmoothQuant:**
1. The input step is $100 \div 127 = 0.787$, so the input `1` becomes `0.787`.
2. The weight step is $2 \div 127 = 0.0157$, so the weight `0.01` becomes `0.0157`.
3. The output is $0.787 \times 2 + 100 \times 0.0157 \approx \mathbf{3.15}$.

**With SmoothQuant:**
1. For each channel, compute a factor $s = \sqrt{\text{input size} \div \text{weight size}}$. Channel 1: $\sqrt{1 \div 2} = 0.707$. Channel 2: $\sqrt{100 \div 0.01} = 100$.
2. Divide each input by $s$: `[1.414, 1.0]`.
3. Multiply each weight by $s$: `[1.414, 1.0]`.
4. Check the true output: $1.414 \times 1.414 + 1.0 \times 1.0 = 3$. Nothing has changed.
5. Now quantize. All four values are of similar size, and the output is about **3.004**.

| Version | Output | Error |
| --- | --- | --- |
| Exact | 3.000 | 0 |
| Plain INT8 | 3.15 | 0.15 |
| SmoothQuant | 3.004 | 0.004 |

**When it happens.** The factors are computed once, before serving, from sample (calibration) data. They are usually folded into the previous layer, so inference does little or no extra work.

The square root shares the difficulty equally between inputs and weights. This is the setting $\alpha = 0.5$ in the code below.

```python
def smooth_factors(x, W, alpha=0.5):
    act = x.abs().amax(0).clamp(min=1e-5)      # per input channel
    wt = W.abs().amax(0).clamp(min=1e-5)
    return act ** alpha / wt ** (1 - alpha)

def w8a8_tensor(x, W):                         # per-tensor activations
    return F.linear(fake_quant(x, 8), fake_quant(W, 8, dim=1))

s = smooth_factors(x, W)
xs, Ws = x / s, W * s                          # same product
print("before", F.mse_loss(w8a8_tensor(x, W), ref).item())
print("after ", F.mse_loss(w8a8_tensor(xs, Ws), ref).item())
```

With LLM Compressor (not run here):

```python
from llmcompressor import oneshot
from llmcompressor.modifiers.smoothquant import SmoothQuantModifier
from llmcompressor.modifiers.gptq import GPTQModifier

recipe = [
    SmoothQuantModifier(smoothing_strength=0.8),
    GPTQModifier(targets="Linear", scheme="W8A8", ignore=["lm_head"]),
]
oneshot(model=model_id, dataset="open_platypus", recipe=recipe,
        num_calibration_samples=512, output_dir="model-int8")
```

---

### GPTQ

- **Problem:** Rounding every weight to its nearest level loses too much at 4 bits.
- **Idea:** Quantize a layer’s weights column by column, and after each step adjust the remaining weights to compensate for the error just introduced. It uses approximate second-order (Hessian) information from calibration data.
- **Limitation:** Results depend on the calibration data, and quantization takes noticeably longer than simple rounding.

#### 1. Why Plain Rounding Fails at 4 Bits

When a linear layer in a neural network runs, it computes:

$$Y = X W^T$$

At 16-bit precision, weights are very fine-grained. When you compress them to **4 bits**, you only have $2^4 = 16$ possible values per group. Simply rounding every weight to its nearest level (**Round-To-Nearest**, or RTN) breaks down for two reasons:

1. **Not all weights matter equally:** Some input features in $X$ have huge magnitudes or are frequently active. Rounding a weight connected to a massive input feature creates a huge error in the output $Y$.
2. **Weights are correlated:** In a neural network, multiple input columns in $X$ often carry similar information. Plain rounding just accepts each error independently. **GPTQ realizes:** *"If Column 1 and Column 2 are correlated, I can nudge Column 2 slightly to cancel out the rounding error I just made in Column 1."*

GPTQ's core idea is **layer-wise error compensation**. It doesn't care if the quantized weight matrix $\hat{W}$ looks slightly different from the original $W$; it only cares that the layer's **output** $X\hat{W}^T$ stays as close as possible to $XW^T$.

#### 2. The Core Intuition (A 2-Weight Example)

Imagine a layer with **2 weights** ($w_1, w_2$) and **2 inputs** ($x_1, x_2$):

$$\text{Output} = (x_1 \cdot w_1) + (x_2 \cdot w_2)$$

Suppose the inputs are perfectly correlated ($x_1 = 10, x_2 = 10$), and the true weights are $w_1 = 1.4, w_2 = 1.4$. The **true output** is:

$$(10 \times 1.4) + (10 \times 1.4) = 14 + 14 = \mathbf{28}$$

Now suppose we compress the weights to **whole integers only**.

- **Method 1: Plain Rounding (RTN)**
  - $w_1 = 1.4 \rightarrow 1$
  - $w_2 = 1.4 \rightarrow 1$
  - **Output:** $(10 \times 1) + (10 \times 1) = \mathbf{20}$ (Error = **8**)

- **Method 2: GPTQ (Quantize + Compensate)**
  1. Round $w_1 = 1.4 \rightarrow 1$. (Rounding down by $0.4$ loses $10 \times 0.4 = 4$ in the output.)
  2. Because $x_2$ moves with $x_1$, **add the lost $0.4$ to $w_2$**:
     $$w_2 = 1.4 + 0.4 = \mathbf{1.8}$$
  3. Now round the adjusted $w_2 = 1.8 \rightarrow \mathbf{2}$.
  - **Output:** $(10 \times 1) + (10 \times 2) = \mathbf{30}$ (Error = **2**)

Even though the weights $(1, 2)$ look *worse* than $(1, 1)$ compared directly to $(1.4, 1.4)$, the **output error dropped from 8 to 2**.

**What if $x_1$ and $x_2$ are independent (uncorrelated)?**
If $x_1$ and $x_2$ do not move together (e.g., sometimes $x_1 = 10, x_2 = 0$, sometimes $x_1 = 0, x_2 = 10$):
- Their correlation is **0**, so the off-diagonal entries of the Hessian ($H$) and its inverse (`Hinv`) are **0**.
- GPTQ multiplies the rounding error by `0` and adds **nothing** to $w_2$.
- It **gracefully falls back to plain rounding** because adjusting $w_2$ would make the error *worse* when $x_1 = 0$ and $x_2 = 10$ (output $20$ vs. true $14$, error of $6$ instead of $4$).

#### 3. What is the Hessian ($H$)?

To measure how sensitive the layer's output MSE loss is to each weight—and how inputs are correlated—GPTQ uses the second derivative (the **Hessian matrix**, $H$):

$$H = 2 X^T X$$

- **Diagonal entries ($H_{ii}$):** How large/important input feature $i$ is.
- **Off-diagonal entries ($H_{ij}$):** How strongly input feature $i$ and feature $j$ are correlated.

Because computing $H$ requires real activations $X$, you pass a small set of **calibration data** (e.g., 512 samples) through the model to record $X$ for each layer.

#### 4. Why `Hinv` Must Be Upper-Triangular

When GPTQ loops from left to right ($i = 0, 1, 2, \dots$), at step $i$:
- **Columns to the left ($0 \dots i-1$)** are **already quantized and frozen**.
- **Columns to the right ($i+1 \dots n-1$)** are **still floating-point** and can be adjusted.

A normal inverse Hessian $H^{-1}$ is full and symmetric—using it would try to nudge already-frozen columns to the left:

$$H^{-1} = \begin{bmatrix} \bullet & \text{right} & \text{right} \\ \text{left} & \bullet & \text{right} \\ \text{left} & \text{left} & \bullet \end{bmatrix}$$

Taking the **upper-triangular Cholesky factor** (`Hinv`) zeros out everything below the diagonal:

$$\text{Hinv} = \begin{bmatrix} d_0 & u_{0,1} & u_{0,2} \\ \mathbf{0} & d_1 & u_{1,2} \\ \mathbf{0} & \mathbf{0} & d_2 \end{bmatrix}$$

- **Left of column $i$:** `0` (never touch already-quantized columns).
- **Diagonal `Hinv[i, i]` ($d_i$):** scales column $i$'s own error.
- **Right of column $i$ `Hinv[i, i+1:]`:** gives the **exact optimal share** of column $i$'s rounding error to push into each remaining unquantized column.

#### 5. Code Walkthrough

```python
def gptq_toy(W, X, bits=4, damp=0.01):
    """W: [out, in], X: [samples, in]. Column by column with compensation."""
    W = W.clone(); n = W.shape[1]

    # 1. Compute and stabilize the Hessian (input correlation matrix)
    H = 2 * X.T @ X
    H += damp * H.diag().mean() * torch.eye(n)

    # 2. Compute upper-triangular Cholesky factor of H^-1
    Hinv = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True
    )

    # 3. Precompute 4-bit quantization parameters (scale, zero-point, bounds)
    s, z, lo, hi = qparams(W, bits, True, dim=1)
    Q = torch.zeros_like(W)

    # 4. Quantize column by column from left to right
    for i in range(n):
        # Quantize column i to its nearest 4-bit level
        Q[:, i:i+1] = dequantize(quantize(W[:, i:i+1], s, z, lo, hi), s, z)

        # Measure scaled rounding error
        err = (W[:, i] - Q[:, i]) / Hinv[i, i]

        # Compensate all remaining unquantized columns (i+1 to end)
        W[:, i+1:] -= err[:, None] * Hinv[i, i+1:][None, :]

    return Q

X = torch.randn(512, 64) @ torch.randn(64, 64)       # correlated inputs
W2 = torch.randn(32, 64)
print("round", F.mse_loss(X @ fake_quant(W2, 4, dim=1).T, X @ W2.T).item())
print("gptq ", F.mse_loss(X @ gptq_toy(W2, X).T, X @ W2.T).item())
```

In a test run GPTQ roughly halved the output error of plain rounding. With LLM Compressor (not run here):

```python
from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier

oneshot(model=model_id, dataset="open_platypus",
        recipe=GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"]),
        num_calibration_samples=512, output_dir="model-gptq")
```

---

### AWQ (Activation-aware Weight Quantization)

- **Problem:** A small fraction of weight channels matter far more than the rest, and weight size alone does not identify them.
- **Idea:** Use activation magnitudes to find the important channels, then scale them up before quantizing so they keep more precision. It needs no backpropagation.

#### 1. Common Misconception: Weight-Only vs. Activation Quantization

- **AWQ** stands for **Activation-aware Weight Quantization**.
- It keeps activations at **16-bit** (`A16`) and only compresses the **weights** to **4-bit** (`W4`).
- It is called "activation-aware" because it uses the magnitude of the activations $X$ to spot the **top ~1% most important ("salient") weight channels** and protect them from rounding error.

#### 2. Why Not All Weights Matter Equally

When a linear layer computes $Y = X W^T$, even if two weights have the exact same value, the rounding error on the output depends completely on the size of the input activation $x$ multiplying it:

- **Small activation:** $x_1 = 0.1$, rounding error on $w_1 = 0.4 \implies$ output error is $0.1 \times 0.4 = \mathbf{0.04}$ (harmless).
- **Huge activation:** $x_2 = 100.0$, rounding error on $w_2 = 0.4 \implies$ output error is $100.0 \times 0.4 = \mathbf{40.0}$ (catastrophic!).

In real LLMs, **roughly 0.1% to 1% of weight channels** are connected to massive activation outliers. If you round them carelessly with plain Round-To-Nearest (RTN), the model's accuracy collapses.

#### 3. Why AWQ Doesn't Just Keep the Top 1% in FP16

The obvious fix would be: *"Just keep those 1% important weights in 16-bit and quantize the other 99% to 4-bit."*

The problem is **hardware**: mixed-precision matrices (99% 4-bit, 1% 16-bit scattered randomly) break fast GPU memory alignment and slow down inference drastically. Instead, AWQ uses **per-channel scaling**.

#### 4. The Core Intuition (A 2-Weight Example)

Imagine a layer computes:

$$\text{Output} = (x_1 \cdot w_1) + (x_2 \cdot w_2)$$

Suppose:
- $x_1 = 1$ (normal channel), $w_1 = 1.4$
- $x_2 = 100$ (outlier/salient channel), $w_2 = 1.4$

The **true output** is:

$$(1 \times 1.4) + (100 \times 1.4) = 1.4 + 140 = \mathbf{141.4}$$

Now suppose we compress weights to **whole integers only**.

- **Method 1: Plain Rounding (RTN)**
  - $w_1 = 1.4 \rightarrow 1$, $w_2 = 1.4 \rightarrow 1$
  - **Output:** $(1 \times 1) + (100 \times 1) = \mathbf{101}$ (Error = **40.4** — massive!)

- **Method 2: AWQ (Scale Up the Important Weight, Scale Down Its Input)**
  AWQ uses a mathematical identity—multiplying a weight by a scaling factor $s$ and dividing its input activation by $s$ **does not change the output at all**:
  $$(x \cdot w) = \left(\frac{x}{s}\right) \cdot (s \cdot w)$$
  Suppose AWQ picks a scaling factor $s = 10$ for the important channel ($x_2$):
  1. **Scale up the weight:** $w_2' = 1.4 \times 10 = \mathbf{14.0}$ *(bigger $\implies$ higher relative precision on the quantization grid!)*
  2. **Round the scaled weight:** $w_2' = 14.0 \rightarrow \mathbf{14}$ (almost zero relative error!).
  3. **Scale down the input activation:** $x_2' = 100 / 10 = \mathbf{10}$.
  4. Normal channel $w_1$ stays $1.4 \rightarrow 1$.
  - **Output:** $(1 \times 1) + (10 \times 14) = 1 + 140 = \mathbf{141}$ (Error = **0.4**!)

*(In a real transformer, the $1/s$ division is fused into the previous layer's LayerNorm or linear weights, so there is **zero extra compute cost** at inference time.)*

#### 5. How AWQ Chooses the Scale Factor $s$

Scaling up a salient weight protects it, **but** if you make $s$ too huge, the rest of the weights in the same group get squished down into fewer quantization levels and lose accuracy.

So AWQ uses a tiny bit of **calibration data** to search for the sweet spot:

$$s = s_X^{\alpha}$$

- $s_X$ is the average magnitude of each activation channel in the calibration data.
- $\alpha$ is a single hyperparameter between `0` and `1` (usually found via a quick grid search over 20 values like `0.0, 0.05, ..., 1.0`) that minimizes the layer's output error $\|XW^T - X' \hat{W}'^T\|_2^2$.
  - $\alpha = 0$: no scaling (plain rounding).
  - $\alpha = 1$: scale completely based on activation magnitude.

#### 6. Code Walkthrough

**Conceptual version (fixed $\alpha$):**

```python
import torch

def awq_toy(W, X, bits=4, alpha=0.5):
    """W: [out, in], X: [samples, in]. Simple per-channel activation-aware scaling."""
    # 1. Measure average activation magnitude per input channel
    act_scale = X.abs().mean(dim=0)  # [in]

    # 2. Compute per-channel scale factor s = act_scale ^ alpha
    s_ch = act_scale.pow(alpha).clamp(min=1e-4)  # [in]

    # 3. Scale weights UP along salient channels
    W_scaled = W * s_ch[None, :]

    # 4. Quantize the scaled weights (standard RTN)
    s, z, lo, hi = qparams(W_scaled, bits, True, dim=1)
    Q_scaled = dequantize(quantize(W_scaled, s, z, lo, hi), s, z)

    # 5. Undo the scale (equivalent to dividing X by s_ch at inference time)
    Q = Q_scaled / s_ch[None, :]
    return Q
```

**Grid-search version (searches for best $\alpha$):**

```python
def awq_toy(W, X, bits=4):
    mag = X.abs().mean(0).clamp(min=1e-5)        # activation importance
    best = None
    for alpha in torch.linspace(0, 1, 11):       # search scaling strength
        s = mag ** alpha
        s = s / (s.max() * s.min()).sqrt()
        Wq = fake_quant(W * s, bits, dim=1) / s
        err = F.mse_loss(X @ Wq.T, X @ W.T).item()
        if best is None or err < best[0]:
            best = (err, alpha.item(), Wq)
    return best

X3 = torch.randn(512, 64); X3[:, :4] *= 20       # four important channels
print(awq_toy(W2, X3)[:2])
```

With LLM Compressor (not run here):

```python
from llmcompressor import oneshot
from llmcompressor.modifiers.awq import AWQModifier

oneshot(model=model_id, dataset="open_platypus",
        recipe=AWQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"]),
        num_calibration_samples=256, output_dir="model-awq")
```

---

### GPTQ vs. AWQ vs. SmoothQuant: Side-by-Side Comparison

The short answer: **GPTQ and AWQ are weight-only** (`W4A16`), while **SmoothQuant quantizes both weights and activations** (`W8A8`).

Even though AWQ and SmoothQuant use almost the **exact same scaling math**—multiplying weights by $s$ and dividing activations by $s$—they do it for **opposite reasons**.

| Feature | GPTQ | AWQ | SmoothQuant |
| --- | --- | --- | --- |
| **Typical Scheme** | **W4A16** (4-bit W, 16-bit A) | **W4A16** (4-bit W, 16-bit A) | **W8A8** (8-bit W, 8-bit A) |
| **Quantizes Activations?** | **No** (kept in FP16/BF16) | **No** (kept in FP16/BF16) | **Yes** (quantized to INT8) |
| **Core Math Trick** | Column-by-column quantization + **Hessian error compensation** | **Per-channel scaling** to protect salient weight channels | **Per-channel scaling** to smooth out activation outliers |
| **Uses Hessian ($H$)?** | Yes ($H = 2X^TX$ + Cholesky inverse) | No — only average activation magnitudes $s_X$ | No — per-channel max/scale |
| **Direction of Scaling** | N/A | **Up on weights** (more precision for important weights) | **Down on activations, up on weights** (both smooth enough for INT8) |
| **Main Bottleneck Solved** | **Memory bandwidth** (smaller weights) | **Memory bandwidth** (smaller weights) | **Compute throughput** (true INT8×INT8 Tensor Cores) |
| **Calibration Sensitivity** | Higher (relies on exact input correlations) | Lower (less overfitting) | Low |
| **Quantization Speed** | Slower (sequential column loop) | Faster (simple grid search over $\alpha$) | Fast |
| **Best Use Case** | Fitting large models into limited VRAM | Same as GPTQ, often faster kernels & less overfitting on chat models | High-throughput serving with INT8 Tensor Cores |

#### The Subtle Difference: AWQ vs. SmoothQuant

Both rely on the exact same mathematical identity: $(x \cdot w) = (x / s) \cdot (s \cdot w)$. However, their goals are completely different:

- **SmoothQuant (`W8A8`):** *"Activations are way harder to quantize than weights because of massive outlier spikes. I'll **push the difficulty from the activations into the weights**—shrinking the activation spikes down and growing the weights slightly—so that **both** fit cleanly into INT8 for fast integer matrix multiplication."*
- **AWQ (`W4A16`):** *"I'm not even going to quantize the activations (they stay FP16). I just **look at** the activation magnitudes to spot the top ~1% most important weights, and I scale those weights up so they don't get crushed when compressed to **4-bit**."*

**Quick Rule of Thumb:**
- **Need maximum VRAM savings** (e.g., fitting a 70B model on fewer GPUs)? Choose **AWQ** or **GPTQ** (`W4A16` cuts weight memory by ~4×). Between the two, **AWQ** is generally preferred for lower calibration overfitting and strong instruction-following quality.
- **Need faster compute on INT8 Tensor Cores** with near-lossless accuracy? Choose **SmoothQuant** (`W8A8` cuts memory by ~2× and speeds up matrix multiplication itself—ideal for compute-bound workloads like long prompt prefill).

---

### QuaRot and SpinQuant

- **Problem:** Outliers still limit how low the bit width can go. Even with SmoothQuant or AWQ, extreme outlier channels still exist. One massive spike (say, $x = 100$) forces the quantization grid to stretch out so far that all the normal values get crushed into zero.
- **Idea:** Multiply by orthogonal rotation matrices that spread outliers evenly across dimensions while leaving the model’s output mathematically unchanged. QuaRot uses random Hadamard rotations; SpinQuant learns the rotations.

Imagine you have a group of 64 numbers where 63 of them are around `1` and one of them is `100`. Instead of trying to measure that spike directly, **put the vector through a blender** (an orthogonal rotation matrix $R$). The blender mixes the numbers evenly so the `100` spike gets smeared out across all 64 dimensions—turning one giant spike into 64 medium-sized numbers (all around `12`).

**Math:** An orthogonal matrix satisfies $R R^T = I$. So if you rotate **both** the input $X$ and the weight $W$ by the same matrix $R$, the rotations cancel out completely:

$$(X R)(W R)^T = X (R R^T) W^T = X W^T$$

**QuaRot vs. SpinQuant:**
- **QuaRot:** Uses **random Hadamard rotations** (fast, fixed math matrices containing only $+1$ and $-1$, so multiplying them is super quick).
- **SpinQuant:** Uses **learned rotations**—it trains the rotation matrix $R$ slightly on calibration data to find the best angle to smear out outliers.

```python
def hadamard(n):                  # n must be a power of 2
    H = torch.ones(1, 1)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / n ** 0.5           # orthogonal

X4 = torch.randn(256, 64); X4[:, 3] *= 50
R = hadamard(64)
Xr, Wr = X4 @ R, W2 @ R           # (x R)(W R)^T equals x W^T
print(X4.abs().max().item(), Xr.abs().max().item())

# This snippet uses a fixed Hadamard rotation to show the idea.
# It does not implement SpinQuant's learned rotations.
```

---

### QuIP# and AQLM (Vector Quantization & Codebooks for ~2-Bit Weights)

#### What Do They Stand For?
- **QuIP#:** **Qu**antization with **I**ncoherence **P**rocessing (Sharp). The `#` denotes the upgraded version of QuIP that adds randomized Hadamard transforms and lattice-based vector quantization (`E8P` codebook).
- **AQLM:** **A**dditive **Q**uantization for **L**anguage **M**odels. It uses multiple small codebooks and adds their outputs together to represent weight vectors accurately at extreme low bit-widths.

#### The Problem
At around 2 bits, rounding each weight separately (**scalar quantization**) leaves only four levels and accuracy collapses:
- At **2 bits**, you only get $2^2 = 4$ possible values (e.g., `-2, -1, 0, +1`).
- At **1 bit**, you only get $2^1 = 2$ possible values (e.g., `-1` and `+1`).

That forces every weight onto a rigid, coarse grid. Even if your model's weights naturally cluster around smooth values like `[-0.2, 0.8, 0.1, -0.5]`, scalar rounding destroys them and accuracy collapses.

#### The Idea
Encode groups of weights together using **codebooks**, choosing the entry that best represents the whole group (**vector quantization**). The cost is slower quantization and more complex decoding kernels.

Instead of compressing **1 weight at a time**, you bundle **4 weights together** into a tiny vector $[w_1, w_2, w_3, w_4]$ and look up the closest matching **pattern** from a **codebook** (a cheat sheet of pre-selected 4-number combinations).

Suppose your codebook has `k = 16` patterns (numbered `0` to `15`, which takes **4 bits** to store):
- **0** $\rightarrow$ `[0.1, 0.0, -0.1, 0.2]` *(all small)*
- **1** $\rightarrow$ `[1.2, 0.9, 0.8, 1.1]` *(all big and positive)*
- **2** $\rightarrow$ `[-1.0, 1.0, -1.0, 1.0]` *(alternating spike)*
- ...
- **15** $\rightarrow$ `[0.0, 0.0, 0.0, 0.0]` *(all zero)*

**Compression math:** You store **4 weights** using only **4 bits total** for the pattern ID:

$$\frac{\log_2(16)}{4} = \frac{4\text{ bits}}{4\text{ weights}} = \mathbf{1\text{ bit per weight}}$$

Yet instead of being stuck with rigid integers like `-1` and `+1`, the decoded weights are **high-precision floats** packed tightly where the neural network's actual weight clusters live.

#### QuIP# vs. AQLM: How They Upgrade Basic Codebooks
- **QuIP# (Incoherence Processing + Lattice Codebook):**
  1. Rotates weights first using **randomized Hadamard transforms** (similar to QuaRot) to smear out outliers so the weights follow a smooth Gaussian distribution.
  2. Uses a structured, mathematically optimal **lattice codebook** instead of running slow k-means training from scratch.
- **AQLM (Additive Quantization):**
  - Instead of one huge codebook (e.g., 16-bit = $65{,}536$ entries), it uses **multiple small codebooks** and adds their vectors together:
    $$\hat{w} = \text{book}_1[\text{idx}_1] + \text{book}_2[\text{idx}_2]$$
  - Two tiny 8-bit codebooks ($256$ entries each) can combine to create $256 \times 256 = 65{,}536$ unique weight patterns with far less storage and search overhead.

#### Code (Core K-Means Vector Quantization)

This snippet demonstrates the core **1-bit-per-weight** vector quantization idea (without QuIP#'s Hadamard/lattice upgrades or AQLM's additive codebooks):

```python
def vq(W, dim=4, k=16, iters=20):   # log2(16) / 4 = 1 bit per weight
    v = W.reshape(-1, dim)
    book = v[torch.randperm(len(v))[:k]].clone()
    for _ in range(iters):
        idx = torch.cdist(v, book).argmin(1)
        for j in range(k):
            if (idx == j).any():
                book[j] = v[idx == j].mean(0)
    idx = torch.cdist(v, book).argmin(1)
    return book[idx].reshape(W.shape), idx, book

Wv = torch.randn(64, 64)
print((Wv - vq(Wv)[0]).pow(2).mean().item())
```

---

### ZeroQuant and ZeroQuant-V2

Even when you use **fine-grained group quantization** for weights (e.g., 64 weights sharing one scale/zero-point) and **per-token dynamic quantization** for activations, you still lose some accuracy because the quantized weight matrix $W_q$ is not identical to the original $W$. There is always a leftover error matrix:

$$E = W - W_q$$

Most methods just throw this error away and accept the accuracy drop.

#### The Core Intuition: Save a Tiny "Patch" for the Biggest Errors

Think of **ZeroQuant-V2** like **JPEG compression plus a tiny overlay of the sharpest details**.

1. **ZeroQuant (V1):** Combines **fine-grained group quantization** for weights with **per-token dynamic quantization** for activations (computing a fresh scale for each input token on the fly), avoiding the need for heavy calibration or retraining.
2. **ZeroQuant-V2:** Adds a **low-rank correction (LoRC)** patch to recover the largest remaining error $E = W - W_q$.
   - Using **SVD** (Singular Value Decomposition), it breaks the error matrix $E$ into ranked directions of importance.
   - By keeping just the **top $r$ directions** as two tiny matrices $A$ and $B$ (just like LoRA), you approximate the original weights as:
     $$W \approx W_q + A B$$

**Why it's so efficient:** For a weight matrix $W$ of shape `128 × 512` (`65,536` parameters) with `rank = 8`:
- $A$ is `128 × 8` (`1,024` numbers)
- $B$ is `8 × 512` (`4,096` numbers)
- Combined, $A$ and $B$ take less than **8%** of the size of $W$, yet they absorb the largest, most structured errors that quantization left behind.

The low-rank correction from V2 keeps the largest directions of the weight error:

```python
def quant_plus_lowrank(W, bits=4, rank=8):
    Wq = group_fake_quant(W, bits, 64)
    U, S, Vh = torch.linalg.svd(W - Wq, full_matrices=False)
    return Wq, U[:, :rank] * S[:rank], Vh[:rank]    # W is about Wq + A @ B

W5 = torch.randn(128, 512)
Wq, A, B = quant_plus_lowrank(W5)
print((W5 - Wq).norm().item(), (W5 - Wq - A @ B).norm().item())
```

---

## 8. Quantization for Training and Fine-Tuning

### Mixed-Precision Training

Forward and backward passes run in FP16 or BF16 while sensitive operations and often a master copy of the weights stay in FP32. FP16 needs **loss scaling**: the loss is multiplied by a large number so small gradients do not underflow to zero. BF16 usually does not need it.

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
model = nn.Linear(16, 1).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
scaler = torch.amp.GradScaler(device)       # needed for FP16, not BF16
xb, yb = torch.randn(8, 16, device=device), torch.randn(8, 1, device=device)

with torch.autocast(device, dtype=torch.float16):
    loss = F.mse_loss(model(xb), yb)
scaler.scale(loss).backward()
scaler.step(opt); scaler.update(); opt.zero_grad()
```

### QLoRA

- **Problem:** LoRA trains few parameters, but the frozen base model still has to fit in GPU memory.
- **Idea:** Store the frozen base in 4-bit and train small FP16 or BF16 adapters on top. It introduced three supporting pieces:
  - **NF4**, a 4-bit format whose 16 levels are spaced to suit normally distributed weights.
  - **Double quantization**, which quantizes the scales themselves.
  - **Paged optimizers**, which move optimizer state to CPU memory when the GPU is about to run out.

With Transformers, bitsandbytes and PEFT (not run here):

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForCausalLM.from_pretrained(
    model_id, quantization_config=bnb, device_map="auto")
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules="all-linear", task_type="CAUSAL_LM"))
model.print_trainable_parameters()
```

---

## 9. Newer Formats and Extreme Low Bit

### Microscaling (MX) Formats

Blocks of 32 values share one exponent scale, and each value is stored in a small format such as FP8, FP6 or FP4. The shared scale restores range that very small formats lack. NVIDIA’s **NVFP4** is a related design with blocks of 16 and an FP8 scale.

A simplified MXFP4-style block quantizer (not bit-exact to the specification):

```python
def mx_fake_quant(x, block=32):
    b = x.reshape(-1, block)
    exp = torch.floor(torch.log2(b.abs().amax(1, keepdim=True).clamp(min=1e-30)))
    scale = 2.0 ** (exp - 2)                    # largest FP4 exponent is 2
    levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])   # E2M1 magnitudes
    mag = (b / scale).abs()
    idx = (mag.unsqueeze(-1) - levels).abs().argmin(-1)
    return (levels[idx] * b.sign() * scale).reshape(x.shape)

m = torch.randn(4, 64)
print((m - mx_fake_quant(m)).abs().mean().item())
```

### BitNet and Ternary Models

BitNet trains from scratch with 1-bit weights. **BitNet b1.58** uses three values (`-1, 0, +1`), so matrix multiplication becomes mostly additions and subtractions. The advantage comes from training this way, not from converting an existing model.

```python
def ternary(w):
    scale = w.abs().mean()
    q = (w / scale.clamp(min=1e-5)).round().clamp(-1, 1)
    return w + (q * scale - w).detach()      # straight-through

class BitLinear(nn.Linear):
    def forward(self, x):
        return F.linear(x, ternary(self.weight), self.bias)
```

This shows ternary weights only. The full BitNet design also quantizes activations and adds normalization.

---

## 10. Tools and File Formats

| Name | What It Is |
| --- | --- |
| **GGUF** | File format used by llama.cpp, supporting many quantization schemes |
| **bitsandbytes** | Library for 8-bit and 4-bit loading, used with QLoRA |
| **torchao** | PyTorch library for quantization and sparsity |
| **LLM Compressor** | Library for producing compressed models for vLLM |
| **TensorRT-LLM & Model Optimizer** | NVIDIA’s inference and quantization tooling |

Creating a 4-bit GGUF file with `llama.cpp` (not run here):

```bash
python convert_hf_to_gguf.py ./hf-model --outfile model-f16.gguf --outtype f16
./llama-quantize model-f16.gguf model-q4.gguf Q4_K_M
./llama-cli -m model-q4.gguf -p "Explain quantization"
```

---

## 11. Evaluating a Quantized Model

Measure accuracy and speed together, against the unquantized model on the same hardware.

- **Quality:** Task benchmarks and your own data. Perplexity is a quick signal but can hide failures in reasoning, code or long context.
- **Speed:** Time to first token (TTFT) and tokens per second, at realistic batch sizes.
- **Memory:** Peak usage including KV cache, not just weight size.

A smaller model is not automatically faster. Without optimized kernels for the format, dequantization overhead can cancel the savings.

---

## 12. Choosing a Method

| Goal | Reasonable Starting Point |
| --- | --- |
| Fit a large model on limited hardware | 4-bit weight-only: AWQ, GPTQ or GGUF |
| High-throughput serving | FP8 weights and activations on supporting hardware |
| Fine-tune on a small GPU | QLoRA |
| Long contexts or many users | Add KV cache quantization |
| Very low bit width with good accuracy | QAT, or rotation and codebook methods |

---

## 13. Glossary

- **Calibration:** Running sample data to estimate value ranges.
- **Scale and zero point:** The two numbers that map floats to integers.
- **Dequantization:** Converting back to an approximate float.
- **PTQ and QAT:** Quantizing after training, or training with quantization simulated.
- **WxAy:** $x$-bit weights and $y$-bit activations.

---

## 14. Further Reading

Search for these papers by title:
- *LLM.int8()* (Dettmers et al., 2022)
- *GPTQ* (Frantar et al., 2022)
- *SmoothQuant* (Xiao et al., 2022)
- *QLoRA* (Dettmers et al., 2023)
- *AWQ* (Lin et al., 2023)
- *QuaRot* (Ashkboos et al., 2024)
- *The Era of 1-bit LLMs* (Ma et al., 2024)