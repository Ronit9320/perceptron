# Perceptron.cpp — Explained

This file implements the simplest possible neural network: a **single perceptron** that learns the AND logic gate from scratch using supervised learning.

---

## The Big Picture

A perceptron takes inputs, multiplies each by a weight, adds a bias, and checks if the result crosses a threshold. If it does → output `1`, otherwise → output `0`. Training adjusts the weights and bias until the perceptron gets every answer right.

```mermaid
graph LR
    x1["x1"] -- "× w0" --> S["Σ weighted sum + b"]
    x2["x2"] -- "× w1" --> S
    S -- "≥ 0 → 1<br>< 0 → 0" --> O["output"]
```

---

## Section 1 — Include & Entry Point (Lines 1–6)

```cpp
#include <cstdio>

int main() {
```

- `<cstdio>` gives us `printf` for formatted output (the C-style I/O header).
- Everything lives inside `main()` — no classes, no separate functions.

---

## Section 2 — Hyperparameters (Lines 7–9)

```cpp
float const lr       = 0.1f;   // learning rate
int   const maxEpoch = 1000;   // stop after this many epochs anyway
```

| Name | Purpose |
|------|---------|
| `lr` (learning rate) | Controls how big each weight adjustment is. Too large → overshoots, too small → learns slowly. `0.1` is a sensible default for this toy problem. |
| `maxEpoch` | Safety cap so the loop can't run forever if something goes wrong. |

---

## Section 3 — Training Data (Lines 11–18)

```cpp
float inputs[4][2] = {
    {0.0f, 0.0f},
    {0.0f, 1.0f},
    {1.0f, 0.0f},
    {1.0f, 1.0f}
};
int targets[4] = {0, 0, 0, 1};   // AND truth table
```

This is the complete AND gate truth table:

| x1 | x2 | AND (target) |
|----|----|:---:|
| 0  | 0  | 0 |
| 0  | 1  | 0 |
| 1  | 0  | 0 |
| 1  | 1  | **1** |

- `inputs` is a 2D array: 4 samples, each with 2 input values.
- `targets` holds the correct answer for each sample.

---

## Section 4 — Weight & Bias Initialisation (Lines 20–22)

```cpp
float w[2] = {0.0f, 0.0f};
float b    = 0.0f;
```

- `w[0]` is the weight for input `x1`, `w[1]` for `x2`.
- `b` is the **bias** — a learnable offset that shifts the decision boundary.
- All start at zero. Training will push them to the right values.

---

## Section 5 — The Training Loop (Lines 24–57)

This is the core of the program. It has two nested loops:

### Outer loop — Epochs (line 26)

```cpp
for (epoch = 0; epoch < maxEpoch; ++epoch) {
```

One **epoch** = one full pass through all 4 training samples. The loop runs until either:
- All 4 samples are classified correctly (`break` on line 56), or
- `maxEpoch` is reached.

### Inner loop — Samples (line 32)

```cpp
for (int s = 0; s < 4; ++s) {
```

Processes each of the 4 input pairs one at a time.

---

### Step A — Forward Pass (Lines 33–38)

```cpp
float x1 = inputs[s][0];
float x2 = inputs[s][1];

float weighted = x1 * w[0] + x2 * w[1] + b;
int   output   = (weighted >= 0.0f) ? 1 : 0;
```

**What happens mathematically:**

```
weighted = x1·w0 + x2·w1 + b
```

Then the **step activation function** fires:
- If `weighted ≥ 0` → neuron outputs `1` (fires)
- If `weighted < 0` → neuron outputs `0` (doesn't fire)

This is the perceptron making its **prediction**.

---

### Step B — Error Calculation (Lines 41–43)

```cpp
int target = targets[s];
int error  = target - output;
if (error == 0) ++correctCount;
```

| target | output | error | meaning |
|--------|--------|-------|---------|
| 0 | 0 | **0** | ✅ Correct |
| 1 | 1 | **0** | ✅ Correct |
| 1 | 0 | **+1** | ❌ Should have fired but didn't → weights too small |
| 0 | 1 | **-1** | ❌ Fired when it shouldn't have → weights too large |

`correctCount` tracks how many of the 4 samples we got right this epoch.

---

### Step C — Weight Update Rule (Lines 46–48)

```cpp
w[0] += lr * (float)error * x1;
w[1] += lr * (float)error * x2;
b    += lr * (float)error;
```

This is the **perceptron learning rule**. The general formula is:

```
wᵢ = wᵢ + lr × error × xᵢ
b  = b  + lr × error
```

**How it works intuitively:**

- If `error == 0` (correct prediction) → nothing changes (multiplying by 0).
- If `error == +1` (should have fired) → weights and bias **increase**, making it more likely to fire next time.
- If `error == -1` (shouldn't have fired) → weights and bias **decrease**, making it less likely to fire.
- The update is **scaled by the input**: if an input was `0`, its weight doesn't change (it wasn't responsible for the error).

> [!TIP]
> The `(float)error` cast converts the `int` error to `float` so the multiplication with `lr` and `x1`/`x2` stays in floating point arithmetic.

---

### Step D — Early Exit (Line 56)

```cpp
if (correctCount == 4) break;
```

If all 4 samples were classified correctly in this epoch, training is done — the perceptron has **converged**.

---

## Section 6 — Summary Output (Lines 59–62)

```cpp
printf("\nConverged after %d epoch(s)\n", epoch + 1);
printf("Final weights: w = [%.3f, %.3f]\n", w[0], w[1]);
printf("Final bias:    b = %.3f\n\n", b);
```

Prints how many epochs it took and the final learned parameters. For AND, you'll typically see something like `w = [0.200, 0.100]`, `b = -0.200`, meaning the decision boundary is:

```
0.2·x1 + 0.1·x2 - 0.2 ≥ 0
```

Only satisfied when both `x1 = 1` **and** `x2 = 1`.

---

## Section 7 — Inference Table (Lines 64–74)

```cpp
for (int s = 0; s < 4; ++s) {
    float x1 = inputs[s][0];
    float x2 = inputs[s][1];
    float weighted = x1 * w[0] + x2 * w[1] + b;
    int   output   = (weighted >= 0.0f) ? 1 : 0;
    printf(" %1.0f  %1.0f |   %d\n", x1, x2, output);
}
```

This re-runs every input through the **trained** perceptron (same forward pass, no learning) and prints a truth table so you can visually verify it learned AND correctly.

Expected output:
```
 x1  x2 | output
--------+-------
  0   0 |   0
  0   1 |   0
  1   0 |   0
  1   1 |   1
```

---

## Data Flow Summary

```mermaid
flowchart TD
    A["Initialise weights to 0"] --> B["Start epoch"]
    B --> C["For each sample: forward pass"]
    C --> D{"Prediction correct?"}
    D -- "Yes" --> E["No weight change"]
    D -- "No" --> F["Update weights via learning rule"]
    E --> G{"All 4 correct?"}
    F --> G
    G -- "No" --> B
    G -- "Yes" --> H["Print final weights & inference table"]
```

> [!NOTE]
> This perceptron can only learn **linearly separable** functions (AND, OR, NAND, NOR). It **cannot** learn XOR — that requires at least one hidden layer (a multi-layer perceptron).
