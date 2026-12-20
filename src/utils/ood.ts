/**
 * Open-set Out-of-Distribution (OOD) scoring utilities:
 *   - Numerically stable free energy: E(x; T) = -T * logSumExp(logits / T)
 *   - Dual OOD gating combining 256-D embedding cosine similarity + energy score
 */

export function computeFreeEnergy(logits: ArrayLike<number>, temperature = 1.0): number {
  const n = logits.length;
  if (n === 0) return 0;
  const T = Number.isFinite(temperature) && temperature > 1e-4 ? temperature : 1.0;

  let maxScaled = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = logits[i] / T;
    if (v > maxScaled) maxScaled = v;
  }
  if (!Number.isFinite(maxScaled)) return 0;

  let sumExp = 0;
  for (let i = 0; i < n; i++) {
    sumExp += Math.exp(logits[i] / T - maxScaled);
  }
  const lse = maxScaled + Math.log(Math.max(sumExp, 1e-30));
  return -T * lse;
}

export function softmaxWithTemperature(logits: ArrayLike<number>, temperature = 1.0): number[] {
  const n = logits.length;
  if (n === 0) return [];
  const T = Number.isFinite(temperature) && temperature > 1e-4 ? temperature : 1.0;

  let maxScaled = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = logits[i] / T;
    if (v > maxScaled) maxScaled = v;
  }

  const exps = new Array<number>(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(logits[i] / T - maxScaled);
    exps[i] = e;
    sum += e;
  }
  const inv = sum > 0 ? 1 / sum : 1 / n;
  for (let i = 0; i < n; i++) {
    exps[i] *= inv;
  }
  return exps;
}

export interface DualOodGateInput {
  maxCosineSimilarity: number;
  oodCosineThreshold: number;
  energyScore?: number;
  energyThreshold?: number;
  normalizedEntropy: number;
  confidence: number;
}

export interface DualOodGateResult {
  isUnknownOod: boolean;
  lowCosine: boolean;
  highEnergy: boolean;
  highEntropyFallback: boolean;
}

export function evaluateDualOodGate(input: DualOodGateInput): DualOodGateResult {
  const lowCosine = input.maxCosineSimilarity < input.oodCosineThreshold;
  const highEnergy =
    input.energyThreshold !== undefined &&
    Number.isFinite(input.energyThreshold) &&
    input.energyScore !== undefined &&
    Number.isFinite(input.energyScore) &&
    input.energyScore > input.energyThreshold;
  const highEntropyFallback = input.normalizedEntropy > 0.88 && input.confidence < 0.28;

  return {
    isUnknownOod: lowCosine || highEnergy || highEntropyFallback,
    lowCosine,
    highEnergy,
    highEntropyFallback,
  };
}
