import { describe, expect, it } from 'vitest';
import {
  computeFreeEnergy,
  evaluateDualOodGate,
  softmaxWithTemperature,
} from '@/utils/ood';

describe('Energy-based OOD scoring and dual gating', () => {
  it('computes numerically stable free energy without overflow on large logits', () => {
    const largeLogits = [1000, 998, 990];
    const T = 0.6229;
    const energy = computeFreeEnergy(largeLogits, T);

    expect(Number.isFinite(energy)).toBe(true);
    // Expected: -T * (1000/T + ln(1 + exp(-2/T) + exp(-10/T))) ≈ -1000.025
    expect(energy).toBeLessThan(-999.9);
    expect(energy).toBeGreaterThan(-1001.0);
  });

  it('computes exact temperature-scaled softmax probabilities summing to 1', () => {
    const logits = [4.0, 2.0, 0.5];
    const probs = softmaxWithTemperature(logits, 0.6229);
    const sum = probs.reduce((a, b) => a + b, 0);

    expect(sum).toBeCloseTo(1.0, 6);
    expect(probs[0]).toBeGreaterThan(probs[1]);
    expect(probs[1]).toBeGreaterThan(probs[2]);
  });

  it('accepts in-distribution samples and rejects high-energy or low-cosine OOD samples', () => {
    // In-distribution: high cosine, low free energy
    const inDist = evaluateDualOodGate({
      maxCosineSimilarity: 0.91,
      oodCosineThreshold: 0.8243,
      energyScore: -8.5,
      energyThreshold: -4.2,
      normalizedEntropy: 0.12,
      confidence: 0.94,
    });
    expect(inDist.isUnknownOod).toBe(false);

    // High-energy OOD despite passing cosine threshold
    const highEnergy = evaluateDualOodGate({
      maxCosineSimilarity: 0.85,
      oodCosineThreshold: 0.8243,
      energyScore: -2.1,
      energyThreshold: -4.2,
      normalizedEntropy: 0.45,
      confidence: 0.62,
    });
    expect(highEnergy.isUnknownOod).toBe(true);
    expect(highEnergy.highEnergy).toBe(true);
    expect(highEnergy.lowCosine).toBe(false);

    // Low-cosine OOD
    const lowCosine = evaluateDualOodGate({
      maxCosineSimilarity: 0.74,
      oodCosineThreshold: 0.8243,
      energyScore: -7.0,
      energyThreshold: -4.2,
      normalizedEntropy: 0.3,
      confidence: 0.71,
    });
    expect(lowCosine.isUnknownOod).toBe(true);
    expect(lowCosine.lowCosine).toBe(true);
  });

  it('falls back cleanly to cosine-only gating when energyThreshold is undefined', () => {
    const res = evaluateDualOodGate({
      maxCosineSimilarity: 0.88,
      oodCosineThreshold: 0.8243,
      energyScore: -1.5,
      energyThreshold: undefined,
      normalizedEntropy: 0.25,
      confidence: 0.85,
    });
    expect(res.isUnknownOod).toBe(false);
    expect(res.highEnergy).toBe(false);
  });
});
