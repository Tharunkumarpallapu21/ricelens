import type {
  ClassScore,
  ImageQualityReport,
  UncertaintyAssessment,
} from '@/types/grainvision';

export interface UncertaintyThresholds {
  confidenceThreshold: number;
  marginThreshold: number;
  entropyThreshold: number;
  temperature?: number;
}

export const DEFAULT_UNCERTAINTY_THRESHOLDS: UncertaintyThresholds = {
  confidenceThreshold: 0.72,
  marginThreshold: 0.25,
  entropyThreshold: 0.55,
};

export function computeUncertainty(
  sortedScores: ClassScore[],
  quality: ImageQualityReport,
  thresholds: UncertaintyThresholds = DEFAULT_UNCERTAINTY_THRESHOLDS,
): UncertaintyAssessment {
  const numClasses = Math.max(2, sortedScores.length);
  const maxProbability = sortedScores[0]?.probability ?? 0;
  const secondBestProbability = sortedScores[1]?.probability ?? 0;
  const margin = maxProbability - secondBestProbability;

  let entropy = 0;
  for (const s of sortedScores) {
    if (s.probability > 1e-12) {
      entropy -= s.probability * Math.log2(s.probability);
    }
  }
  const maxEntropy = Math.log2(numClasses);
  const normalizedEntropy = maxEntropy > 0 ? entropy / maxEntropy : 0;

  const isLowConfidence = maxProbability < thresholds.confidenceThreshold;
  const isAmbiguousMargin = margin < thresholds.marginThreshold;
  const isHighEntropy = normalizedEntropy > thresholds.entropyThreshold;

  const reasons: string[] = [];
  if (quality.suitabilityStatus === 'unsuitable') {
    reasons.push('Image failed basic input-suitability checks.');
  }
  if (isLowConfidence) {
    reasons.push(
      `Top score (${(maxProbability * 100).toFixed(1)}%) is below the review threshold (${(thresholds.confidenceThreshold * 100).toFixed(0)}%).`,
    );
  }
  if (isAmbiguousMargin) {
    reasons.push(
      `Small margin (${(margin * 100).toFixed(1)}%) between top two candidate varieties (${sortedScores[0]?.variety} vs. ${sortedScores[1]?.variety}).`,
    );
  }
  if (isHighEntropy) {
    reasons.push(
      `Elevated prediction entropy (${normalizedEntropy.toFixed(2)} normalized), indicating spread across multiple varieties.`,
    );
  }
  if (quality.warnings.length > 0 && quality.suitabilityStatus === 'caution') {
    reasons.push('Capture conditions differ from the controlled training domain.');
  }

  const requiresReview = reasons.length > 0;
  let recommendedAction =
    'Prediction score meets operational thresholds, though model confidence is not a guarantee of biological identity.';
  if (quality.suitabilityStatus === 'unsuitable') {
    recommendedAction =
      'Do not accept this prediction. Capture a clear, properly exposed single-grain image on a dark uniform background.';
  } else if (requiresReview) {
    recommendedAction =
      'Flag for manual inspection against Rice Atlas reference morphology before recording as verified.';
  }

  return {
    maxProbability,
    secondBestProbability,
    margin,
    entropy,
    normalizedEntropy,
    calibratedTemperature: thresholds.temperature,
    isLowConfidence,
    isAmbiguousMargin,
    isHighEntropy,
    requiresReview,
    reasons,
    recommendedAction,
  };
}
