// Perceptron: learns the AND logic gate from scratch.
// No STL algorithms, no classes, no third-party libs — plain procedural C++.

#include <cstdio>

int main() {
  // ── Hyperparameters ────────────────────────────────────────────────
  float const lr = 0.1f;     // learning rate
  int const maxEpoch = 1000; // stop after this many epochs anyway

  // ── AND gate training data (4 samples, 2 inputs) ───────────────────
  float inputs[4][2] = {{0.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}};
  int targets[4] = {0, 0, 0, 1}; // AND truth table

  // ── Weight & bias initialisation (all zeros) ───────────────────────
  float w[2] = {0.0f, 0.0f};
  float b = 0.0f;

  // ── Training loop ──────────────────────────────────────────────────
  int epoch;
  for (epoch = 0; epoch < maxEpoch; ++epoch) {
    int correctCount = 0;

    printf("Epoch %3d | ", epoch + 1);

    // Process each of the 4 samples in order
    for (int s = 0; s < 4; ++s) {
      float x1 = inputs[s][0];
      float x2 = inputs[s][1];

      // Forward pass: weighted sum + step activation
      float weighted = x1 * w[0] + x2 * w[1] + b;
      int output = (weighted >= 0.0f) ? 1 : 0;

      // Error & convergence tracking
      int target = targets[s];
      int error = target - output;
      // printf("error - %d", error);
      if (error == 0)
        ++correctCount;

      // Weight update rule (only when prediction is wrong)
      w[0] += lr * (float)error * x1;
      w[1] += lr * (float)error * x2;
      b += lr * (float)error;

      printf("%d ", output);
    }

    printf("| w = [%.3f, %.3f]  b = %.3f\n", w[0], w[1], b);

    // Early exit when the full batch is classified correctly
    if (correctCount == 4)
      break;
  }

  // ── Summary ────────────────────────────────────────────────────────
  printf("\nConverged after %d epoch(s)\n", epoch + 1);
  printf("Final weights: w = [%.3f, %.3f]\n", w[0], w[1]);
  printf("Final bias:    b = %.3f\n\n", b);

  // ── Inference table ────────────────────────────────────────────────
  printf("=== Inference (AND gate) ===\n");
  printf(" x1  x2 | output\n");
  printf("--------+-------\n");
  for (int s = 0; s < 4; ++s) {
    float x1 = inputs[s][0];
    float x2 = inputs[s][1];
    float weighted = x1 * w[0] + x2 * w[1] + b;
    int output = (weighted >= 0.0f) ? 1 : 0;
    printf(" %1.0f  %1.0f |   %d\n", x1, x2, output);
  }

  return 0;
}
