export type RiceVariety = string;

export type RecognitionOutcome =
  | 'identified'
  | 'uncertain'
  | 'unknown_variety'
  | 'no_rice_detected'
  | 'unsuitable_image';

export type ThemeMode = 'light' | 'dark';

export type ReviewStatus = 'auto_accepted' | 'review_required' | 'verified' | 'flagged';

export interface ClassScore {
  variety: RiceVariety;
  probability: number;
  logit?: number;
}

export interface ImageQualityReport {
  width: number;
  height: number;
  fileSizeBytes: number;
  mimeType: string;
  aspectRatio: number;
  meanLuminance: number; // 0-255
  stdLuminance: number; // contrast proxy
  blurVariance: number; // Laplacian variance proxy
  darkPixelRatio: number; // 0-1
  brightPixelRatio: number; // 0-1
  foregroundRatio: number; // estimated non-background pixel fraction
  isBlank: boolean;
  isBlurry: boolean;
  isUnderexposed: boolean;
  isOverexposed: boolean;
  isLowResolution: boolean;
  isExtremeAspect: boolean;
  suitabilityStatus: 'suitable' | 'caution' | 'unsuitable';
  warnings: string[];
}

export interface UncertaintyAssessment {
  maxProbability: number;
  secondBestProbability: number;
  margin: number;
  entropy: number; // Shannon entropy (bits)
  normalizedEntropy: number; // 0..1
  energyScore?: number;
  calibratedTemperature?: number;
  isLowConfidence: boolean;
  isAmbiguousMargin: boolean;
  isHighEntropy: boolean;
  requiresReview: boolean;
  reasons: string[];
  recommendedAction: string;
}

export interface InferenceResult {
  id: string;
  outcome: RecognitionOutcome;
  ricePresenceScore: number;
  maxCosineSimilarity: number;
  energyScore?: number;
  predictedVariety: RiceVariety | null;
  scores: ClassScore[];
  confidence: number;
  uncertainty: UncertaintyAssessment;
  quality: ImageQualityReport;
  processingDurationMs: number;
  modelVersion: string;
  backend: string;
  gradCamAvailable: boolean;
  gradCamDataUrl?: string;
  preprocessedDataUrl?: string;
  timestamp: string;
  fileName: string;
  warnings: string[];
}

export interface HistoryRecord {
  id: string;
  fileName: string;
  thumbnailDataUrl: string;
  predictedVariety: RiceVariety;
  outcome?: RecognitionOutcome;
  ricePresenceScore?: number;
  scores: ClassScore[];
  confidence: number;
  uncertaintyReasons: string[];
  qualityStatus: ImageQualityReport['suitabilityStatus'];
  qualityWarnings: string[];
  timestamp: string;
  modelVersion: string;
  processingDurationMs: number;
  reviewStatus: ReviewStatus;
  notes?: string;
  source: 'single' | 'batch' | 'camera';
}

export type BatchItemStatus =
  | 'queued'
  | 'processing'
  | 'completed'
  | 'failed'
  | 'cancelled';

export interface BatchItem {
  id: string;
  file: File;
  fileName: string;
  fileSizeBytes: number;
  previewUrl: string;
  status: BatchItemStatus;
  result?: InferenceResult;
  error?: string;
  reviewStatus?: ReviewStatus;
}

export interface DynamicVarietyItem {
  id: string;
  name: string;
  classIndex: number;
  image: string;
  sampleCount: number;
  sources: string[];
  license: string;
}

export interface ModelMetadata {
  modelVersion: string;
  architectureName: string;
  displayName: string;
  framework: string;
  inputShape: [number, number, number];
  pixelNormalization: {
    mode: 'scale_0_1';
    divisor: number;
  };
  colorSpace: 'RGB';
  detectorUrl?: string;
  classifierUrl?: string;
  classes: RiceVariety[];
  varieties?: DynamicVarietyItem[];
  lastConvLayerName: string;
  embeddingLayerName?: string;
  parameterCount: number;
  trainedAt: string;
  datasetVersion?: string;
  ricePresenceThreshold?: number;
  oodCosineThreshold?: number;
  energyThreshold?: number;
  temperature: number;
  confidenceThreshold: number;
  marginThreshold: number;
  entropyThreshold: number;
  classCentroids?: number[][];
  sha256Weights?: string;
  sha256Detector?: string;
  sha256Classifier?: string;
  sourceScript: string;
  notes?: string;
}

export interface ClassMetrics {
  variety: RiceVariety;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface BaselineComparison {
  modelName: string;
  type: 'cnn' | 'classical_ml';
  accuracy: number;
  macroPrecision: number;
  macroRecall: number;
  macroF1: number;
  weightedF1: number;
  trainSamples: number;
  testSamples: number;
  featureType: string;
  trainingTimeSeconds: number;
  inferenceMsPerImage: number;
  notes: string;
}

export interface TrainingHistoryPoint {
  epoch: number;
  trainLoss: number;
  valLoss: number;
  trainAccuracy: number;
  valAccuracy: number;
  learningRate?: number;
}

export interface EvaluationArtifacts {
  generatedAt: string;
  modelVersion: string;
  architectureSummary: {
    name: string;
    inputShape: [number, number, number];
    parameterCount: number;
    layers: Array<{
      name: string;
      type: string;
      outputShape: string;
      params: number;
    }>;
  };
  trainingConfig: {
    seed: number;
    optimizer: string;
    initialLearningRate: number;
    lossFunction: string;
    batchSize: number;
    maxEpochs: number;
    epochsTrained: number;
    bestEpoch: number;
    earlyStoppingPatience: number;
    augmentation: string[];
    splitRatio: { train: number; val: number; test: number };
  };
  datasetSummary: {
    name: string;
    source: string;
    licenseNote: string;
    totalRawImages: number;
    corruptedCount: number;
    duplicateCount: number;
    selectedTotal: number;
    splitCounts: { train: number; val: number; test: number };
    perClassCounts: Record<RiceVariety, { raw: number; selected: number; train: number; val: number; test: number }>;
    imageDimensionsSample: string;
    exclusionNotes: string[];
  };
  metrics: {
    accuracy: number;
    macroPrecision: number;
    macroRecall: number;
    macroF1: number;
    weightedF1: number;
    expectedCalibrationError: number;
    calibratedTemperature: number;
    rawTestLogLoss: number;
    calibratedTestLogLoss: number;
    perClass: ClassMetrics[];
    confusionMatrix: number[][];
    classes: RiceVariety[];
    testSampleCount: number;
  };
  latency: {
    pythonCpuMeanMs: number;
    pythonCpuP95Ms: number;
    sampleCount: number;
  };
  trainingHistory: TrainingHistoryPoint[];
  baselines: BaselineComparison[];
  paritySamples?: Array<{
    sampleId: string;
    fileName: string;
    trueClass: RiceVariety;
    pythonPred: RiceVariety;
    pythonProbs: number[];
  }>;
  paritySummary?: {
    checkedCount: number;
    exactMatchCount: number;
    maxAbsProbDiff: number;
    note: string;
  };
  limitations: string[];
  reproducibility: {
    pythonVersion: string;
    tensorflowVersion: string;
    numpyVersion: string;
    sklearnVersion: string;
    opencvVersion: string;
    command: string;
    weightsSha256: string;
  };
}

export interface AtlasVarietyInfo {
  id: RiceVariety;
  displayName: string;
  grainType: string;
  botanicalNote: string;
  verifiedDescription: string;
  morphology: {
    lengthClass: string;
    widthProfile: string;
    aspectImpression: string;
    surfaceAppearance: string;
    tipGeometry: string;
  };
  visualDistinguishingFeatures: string[];
  similarVarieties: Array<{
    variety: RiceVariety;
    differenceNote: string;
  }>;
  referenceImages: Array<{
    src: string;
    caption: string;
    source: string;
    license: string;
  }>;
}
