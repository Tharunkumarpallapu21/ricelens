import { describe, expect, it } from 'vitest';
import { readPresenceScore, validateProbabilities, validateEmbedding, validateOodOutput, validateInferenceMetadata } from '@/utils/inferenceGuards';
import type { ModelMetadata } from '@/types/grainvision';

const valid = {
  detectorUrl: '/detector.json', classifierUrl: '/classifier.json', embeddingLayerName: 'embedding',
  classes: ['A', 'B'], inputShape: [96,96,3], colorSpace: 'RGB',
  pixelNormalization: {mode:'scale_0_1',divisor:255},
  ricePresenceThreshold: .65, oodCosineThreshold: .82, confidenceThreshold: .45,
  marginThreshold: .12, entropyThreshold: .72, temperature: .62,
  classCentroids: [[1,0],[0,1]],
} as ModelMetadata;

describe('fail-closed inference guards', () => {
  it('requires complete metadata and valid centroids', () => {
    expect(() => validateInferenceMetadata(valid)).not.toThrow();
    expect(() => validateInferenceMetadata({...valid,detectorUrl:undefined})).toThrow();
    expect(() => validateInferenceMetadata({...valid,classCentroids:undefined})).toThrow();
    expect(() => validateInferenceMetadata({...valid,classCentroids:[[0,0],[0,1]]})).toThrow();
    expect(() => validateInferenceMetadata({...valid,classes:['A','A']})).toThrow();
  });
  it('rejects invalid detector outputs', () => {
    expect(readPresenceScore([0])).toBe(0);
    expect(readPresenceScore([.94])).toBe(.94);
    for (const x of [[],[NaN],[Infinity],[-.1],[1.1],[.2,.8]]) expect(() => readPresenceScore(x)).toThrow();
  });
  it('validates classifier output count, range and normalization', () => {
    expect(() => validateProbabilities([.7,.3],2)).not.toThrow();
    for (const x of [[1],[.7,.7],[NaN,0],[1.2,-.2]]) expect(() => validateProbabilities(x,2)).toThrow();
  });
  it('rejects invalid embeddings and missing required energy', () => {
    expect(() => validateEmbedding([1,2],2)).not.toThrow();
    expect(() => validateEmbedding([0,0],2)).toThrow();
    expect(() => validateEmbedding([1],2)).toThrow();
    expect(() => validateEmbedding([NaN,1],2)).toThrow();
    expect(() => validateOodOutput(.9,undefined,-3)).toThrow();
    expect(() => validateOodOutput(NaN,undefined,undefined)).toThrow();
  });
});
