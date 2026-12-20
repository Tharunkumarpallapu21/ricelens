import type { ModelMetadata } from '@/types/grainvision';

const isProbability = (value: unknown): value is number =>
  typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1;

export function validateInferenceMetadata(m: ModelMetadata): void {
  if (!m.detectorUrl || !m.classifierUrl || !m.embeddingLayerName)
    throw new Error('Incomplete rice recognition model package.');
  if (!Array.isArray(m.inputShape) || m.inputShape.length !== 3 ||
      m.inputShape[2] !== 3 || !m.inputShape.every(n => Number.isInteger(n) && n > 0) ||
      m.colorSpace !== 'RGB' || m.pixelNormalization?.mode !== 'scale_0_1' ||
      m.pixelNormalization.divisor !== 255)
    throw new Error('Invalid model input specification.');
  if (!Array.isArray(m.classes) || m.classes.length < 2 ||
      m.classes.some(c => typeof c !== 'string' || !c.trim()) ||
      new Set(m.classes).size !== m.classes.length)
    throw new Error('Invalid model class mapping.');
  if (!isProbability(m.ricePresenceThreshold) || !isProbability(m.oodCosineThreshold) ||
      !isProbability(m.confidenceThreshold) || !isProbability(m.marginThreshold) ||
      !isProbability(m.entropyThreshold) || !Number.isFinite(m.temperature) ||
      m.temperature <= 0 || (m.energyThreshold !== undefined && !Number.isFinite(m.energyThreshold)))
    throw new Error('Invalid model decision thresholds.');
  const centroids = m.classCentroids;
  if (!Array.isArray(centroids) || centroids.length !== m.classes.length ||
      !Array.isArray(centroids[0]) || !centroids[0].length ||
      centroids.some(c => !Array.isArray(c) || c.length !== centroids[0].length ||
        c.some(n => !Number.isFinite(n)) || Math.abs(Math.hypot(...c) - 1) > 0.01))
    throw new Error('Missing or invalid normalized class centroids.');
}

export function readPresenceScore(values: ArrayLike<number>): number {
  if (values.length !== 1 || !isProbability(values[0]))
    throw new Error('Invalid rice-presence detector output.');
  return values[0];
}

export function validateProbabilities(values: ArrayLike<number>, count: number): void {
  if (values.length !== count) throw new Error('Classifier output does not match class mapping.');
  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    if (!isProbability(values[i])) throw new Error('Invalid classifier probability.');
    sum += values[i];
  }
  if (Math.abs(sum - 1) > 0.01) throw new Error('Classifier probabilities do not sum to one.');
}

export function validateEmbedding(values: ArrayLike<number>, dimensions: number): void {
  if (values.length !== dimensions) throw new Error('Embedding and centroid dimensions differ.');
  let norm = 0;
  for (let i = 0; i < values.length; i++) {
    if (!Number.isFinite(values[i])) throw new Error('Invalid classifier embedding.');
    norm += values[i] * values[i];
  }
  if (!Number.isFinite(norm) || norm <= 1e-12) throw new Error('Degenerate classifier embedding.');
}

export function validateOodOutput(cosine: number, energy: number | undefined, threshold: number | undefined): void {
  if (!Number.isFinite(cosine) || cosine < -1.001 || cosine > 1.001 ||
      (energy !== undefined && !Number.isFinite(energy)) ||
      (threshold !== undefined && energy === undefined))
    throw new Error('Invalid or incomplete out-of-distribution output.');
}
