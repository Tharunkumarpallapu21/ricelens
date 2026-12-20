import { describe, expect, it } from 'vitest';
import { computeUncertainty } from '@/utils/uncertainty';
import type { ImageQualityReport } from '@/types/grainvision';

const baseQuality: ImageQualityReport = {
  width: 250,
  height: 250,
  fileSizeBytes: 8000,
  mimeType: 'image/jpeg',
  aspectRatio: 1,
  meanLuminance: 40,
  stdLuminance: 55,
  blurVariance: 240,
  darkPixelRatio: 0.72,
  brightPixelRatio: 0.02,
  foregroundRatio: 0.16,
  isBlank: false,
  isBlurry: false,
  isUnderexposed: false,
  isOverexposed: false,
  isLowResolution: false,
  isExtremeAspect: false,
  suitabilityStatus: 'suitable',
  warnings: [],
};

describe('uncertainty assessment', () => {
  it('clears high-confidence well-separated predictions on suitable images', () => {
    const u = computeUncertainty(
      [
        { variety: 'Basmati', probability: 0.96 },
        { variety: 'Jasmine', probability: 0.03 },
        { variety: 'Arborio', probability: 0.005 },
        { variety: 'Ipsala', probability: 0.003 },
        { variety: 'Karacadag', probability: 0.002 },
      ],
      baseQuality,
    );
    expect(u.requiresReview).toBe(false);
    expect(u.isLowConfidence).toBe(false);
    expect(u.isAmbiguousMargin).toBe(false);
    expect(u.margin).toBeCloseTo(0.93, 4);
  });

  it('flags ambiguous top-2 margin and low confidence for review', () => {
    const u = computeUncertainty(
      [
        { variety: 'Basmati', probability: 0.44 },
        { variety: 'Jasmine', probability: 0.41 },
        { variety: 'Arborio', probability: 0.06 },
        { variety: 'Ipsala', probability: 0.05 },
        { variety: 'Karacadag', probability: 0.04 },
      ],
      baseQuality,
    );
    expect(u.requiresReview).toBe(true);
    expect(u.isLowConfidence).toBe(true);
    expect(u.isAmbiguousMargin).toBe(true);
    expect(u.isHighEntropy).toBe(true);
    expect(u.reasons.length).toBeGreaterThanOrEqual(2);
  });

  it('always flags unsuitable images regardless of Softmax confidence', () => {
    const u = computeUncertainty(
      [
        { variety: 'Arborio', probability: 0.99 },
        { variety: 'Basmati', probability: 0.005 },
        { variety: 'Ipsala', probability: 0.002 },
        { variety: 'Jasmine', probability: 0.002 },
        { variety: 'Karacadag', probability: 0.001 },
      ],
      { ...baseQuality, isBlank: true, suitabilityStatus: 'unsuitable', warnings: ['Blank frame'] },
    );
    expect(u.requiresReview).toBe(true);
    expect(u.recommendedAction).toMatch(/do not accept/i);
  });
});
