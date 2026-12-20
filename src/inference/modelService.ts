import * as tf from '@tensorflow/tfjs';
import { validateInferenceMetadata, readPresenceScore, validateProbabilities, validateEmbedding, validateOodOutput } from '@/utils/inferenceGuards';
import type {
  ClassScore,
  InferenceResult,
  ModelMetadata,
  RecognitionOutcome,
  RiceVariety,
} from '@/types/grainvision';
import {
  analyzeImageQuality,
  createPreprocessedPreview,
} from '@/utils/imageQuality';
import { computeUncertainty } from '@/utils/uncertainty';
import { computeFreeEnergy, evaluateDualOodGate, softmaxWithTemperature } from '@/utils/ood';
import { generateRecordId } from '@/utils/format';
import { workerClient } from '@/inference/workerClient';
import { recordInferenceTelemetry } from '@/utils/telemetry';

export type ModelLoadState = 'idle' | 'loading' | 'ready' | 'error';

export interface LoadProgress {
  fraction: number;
  label: string;
}

function l2Normalize(vec: Float32Array | number[]): Float32Array {
  let sum = 0;
  for (let i = 0; i < vec.length; i++) sum += vec[i] * vec[i];
  const norm = Math.sqrt(sum) || 1;
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] / norm;
  return out;
}

function cosineDot(a: Float32Array, b: number[]): number {
  let s = 0;
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i++) s += a[i] * b[i];
  return s;
}

class RiceLensModelService {
  private detectorModel: tf.LayersModel | null = null;
  private classifierModel: tf.LayersModel | null = null;
  private embeddingModel: tf.LayersModel | null = null;
  private convExtractor: tf.LayersModel | null = null;
  private tailClassifier: tf.LayersModel | null = null;
  private metadata: ModelMetadata | null = null;
  private loadPromise: Promise<ModelMetadata> | null = null;
  private state: ModelLoadState = 'idle';
  private activeBackend = 'uninitialized';
  private lastError: string | null = null;
  private gradCamSupported = false;
  private usingWorker = false;
  private gradCamLoadPromise: Promise<void> | null = null;

  getState(): {
    state: ModelLoadState;
    backend: string;
    error: string | null;
    metadata: ModelMetadata | null;
    gradCamSupported: boolean;
  } {
    return {
      state: this.state,
      backend: this.activeBackend,
      error: this.lastError,
      metadata: this.metadata,
      gradCamSupported: this.gradCamSupported,
    };
  }

  async ensureLoaded(onProgress?: (p: LoadProgress) => void): Promise<ModelMetadata> {
    if (this.state === 'ready' && (this.usingWorker || (this.detectorModel && this.classifierModel && this.embeddingModel)) && this.metadata) {
      onProgress?.({ fraction: 1, label: 'Models ready' });
      return this.metadata;
    }
    if (this.loadPromise) {
      return this.loadPromise;
    }

    this.state = 'loading';
    this.lastError = null;
    this.loadPromise = this._loadInternal(onProgress).catch((err) => {
      this.state = 'error';
      this.lastError = err instanceof Error ? err.message : 'Failed to load recognition models.';
      this.loadPromise = null;
      throw err;
    });
    return this.loadPromise;
  }

  private async _initBackend(): Promise<void> {
    try {
      await tf.setBackend('webgl');
      await tf.ready();
      this.activeBackend = tf.getBackend();
    } catch {
      await tf.setBackend('cpu');
      await tf.ready();
      this.activeBackend = tf.getBackend();
    }
  }

  private async _loadInternal(
    onProgress?: (p: LoadProgress) => void,
  ): Promise<ModelMetadata> {
    if (workerClient.isSupported()) {
      try {
        const res = await workerClient.init(onProgress);
        validateInferenceMetadata(res.metadata);
        this.metadata = res.metadata;
        this.activeBackend = `${res.backend} (worker)`;
        this.usingWorker = true;
        this.gradCamSupported = Boolean(res.metadata.lastConvLayerName);
        this.state = 'ready';
        return res.metadata;
      } catch {
        this.usingWorker = false;
      }
    }

    onProgress?.({ fraction: 0.08, label: 'Initializing runtime' });
    await this._initBackend();

    onProgress?.({ fraction: 0.16, label: 'Fetching model metadata' });
    const metaResp = await fetch('/models/metadata.json', { cache: 'no-cache' });
    if (!metaResp.ok) {
      throw new Error(`Model metadata unavailable (HTTP ${metaResp.status}).`);
    }
    const metadata = (await metaResp.json()) as ModelMetadata;
    validateInferenceMetadata(metadata);

    const detectorPath = metadata.detectorUrl;
    const classifierPath = metadata.classifierUrl ?? '/models/model.json';

    if (detectorPath) {
      onProgress?.({ fraction: 0.28, label: 'Loading rice-presence detector' });
      this.detectorModel = await tf.loadLayersModel(detectorPath);
    }

    onProgress?.({ fraction: 0.45, label: 'Loading variety classifier' });
    const loadedCls = await tf.loadLayersModel(classifierPath, {
      onProgress: (fraction) => {
        onProgress?.({
          fraction: 0.45 + fraction * 0.42,
          label: `Loading classifier (${Math.round(fraction * 100)}%)`,
        });
      },
    });

    this.classifierModel = loadedCls;
    this.metadata = metadata;

    // Embedding extractor for Open-Set OOD / unknown-variety rejection
    if (metadata.embeddingLayerName) {
      try {
        const embLayer = loadedCls.getLayer(metadata.embeddingLayerName);
        this.embeddingModel = tf.model({
          inputs: loadedCls.inputs,
          outputs: embLayer.output as tf.SymbolicTensor,
        });
      } catch {
        this.embeddingModel = null;
      }
    }

    if (!this.detectorModel || !this.embeddingModel) throw new Error('Required recognition models unavailable.');
    this._setupGradCamSubmodels(loadedCls, metadata.lastConvLayerName);

    onProgress?.({ fraction: 0.92, label: 'Warming up neural graphs' });
    const [h, w, c] = metadata.inputShape;
    tf.tidy(() => {
      const dummy = tf.zeros([1, h, w, c]);
      if (this.detectorModel) {
        readPresenceScore((this.detectorModel.predict(dummy) as tf.Tensor).dataSync());
      }
      validateProbabilities((loadedCls.predict(dummy) as tf.Tensor).dataSync(), metadata.classes.length);
    });

    this.state = 'ready';
    onProgress?.({ fraction: 1, label: 'Models ready' });
    return metadata;
  }

  private _setupGradCamSubmodels(model: tf.LayersModel, lastConvLayerName: string): void {
    try {
      const convLayer = model.getLayer(lastConvLayerName);
      const convIdx = model.layers.indexOf(convLayer);
      if (convIdx < 0 || convIdx >= model.layers.length - 1) {
        this.gradCamSupported = false;
        return;
      }

      this.convExtractor = tf.model({
        inputs: model.inputs,
        outputs: convLayer.output as tf.SymbolicTensor,
      });

      const outShape = convLayer.outputShape as Array<number | null>;
      const tailInput = tf.input({ shape: outShape.slice(1) as number[] });
      let x: tf.SymbolicTensor = tailInput;
      for (let i = convIdx + 1; i < model.layers.length; i++) {
        x = model.layers[i].apply(x) as tf.SymbolicTensor;
      }
      this.tailClassifier = tf.model({
        inputs: tailInput,
        outputs: x,
      });
      this.gradCamSupported = true;
    } catch {
      this.convExtractor = null;
      this.tailClassifier = null;
      this.gradCamSupported = false;
    }
  }

  private _preprocessImageToTensor(
    img: HTMLImageElement,
    inputShape: [number, number, number],
  ): tf.Tensor4D {
    const [height, width] = inputShape;
    return tf.tidy(() => {
      const canvas = document.createElement('canvas');
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        throw new Error('Could not acquire 2D canvas context for preprocessing.');
      }
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(img, 0, 0, width, height);

      const raw = tf.browser.fromPixels(canvas, 3).toFloat();
      const divisor = this.metadata?.pixelNormalization.divisor ?? 255;
      return raw.div(divisor).expandDims(0) as tf.Tensor4D;
    });
  }

  private _applyTemperatureCalibration(probs: number[], temperature: number): number[] {
    if (!Number.isFinite(temperature) || Math.abs(temperature - 1.0) < 1e-4) {
      return probs;
    }
    const eps = 1e-12;
    const scaledLogits = probs.map((p) => Math.log(Math.max(p, eps)) / temperature);
    const maxLogit = Math.max(...scaledLogits);
    const exps = scaledLogits.map((z) => Math.exp(z - maxLogit));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map((e) => e / sum);
  }

  private _computeGradCamDataUrl(
    inputTensor: tf.Tensor4D,
    targetClassIdx: number,
    outWidth: number,
    outHeight: number,
  ): string | undefined {
    if (!this.convExtractor || !this.tailClassifier || !this.gradCamSupported) {
      return undefined;
    }

    let convOutput: tf.Tensor4D | null = null;
    let gradsTensor: tf.Tensor | null = null;
    let heatmapTensor: tf.Tensor2D | null = null;

    try {
      convOutput = this.convExtractor.predict(inputTensor) as tf.Tensor4D;

      const gradFn = tf.grad((act: tf.Tensor) => {
        const out = this.tailClassifier!.apply(act, { training: false }) as tf.Tensor;
        const eps = tf.scalar(1e-7);
        const clipped = tf.clipByValue(out, 1e-7, 1.0);
        const logProb = tf.log(clipped.add(eps));
        return tf.gather(logProb, [targetClassIdx], 1).squeeze();
      });

      gradsTensor = gradFn(convOutput);

      heatmapTensor = tf.tidy(() => {
        const g = gradsTensor as tf.Tensor4D;
        const weights = tf.mean(g, [0, 1, 2]);
        const acts = (convOutput as tf.Tensor4D).squeeze([0]);
        const weighted = tf.sum(acts.mul(weights), -1);
        const relu = tf.relu(weighted);
        const maxVal = tf.max(relu);
        const maxNum = maxVal.dataSync()[0];
        if (maxNum <= 1e-10 || !Number.isFinite(maxNum)) {
          return tf.zeros([acts.shape[0] ?? 1, acts.shape[1] ?? 1]) as tf.Tensor2D;
        }
        return relu.div(maxNum) as tf.Tensor2D;
      });

      const [hmH, hmW] = heatmapTensor.shape;
      const hmData = heatmapTensor.dataSync();

      const lowCanvas = document.createElement('canvas');
      lowCanvas.width = hmW;
      lowCanvas.height = hmH;
      const lowCtx = lowCanvas.getContext('2d');
      if (!lowCtx) return undefined;

      const imgData = lowCtx.createImageData(hmW, hmH);
      for (let i = 0; i < hmData.length; i++) {
        const v = Math.min(1, Math.max(0, hmData[i]));
        const [r, g, b] = mapScientificHeatmapColor(v);
        imgData.data[i * 4] = r;
        imgData.data[i * 4 + 1] = g;
        imgData.data[i * 4 + 2] = b;
        imgData.data[i * 4 + 3] = Math.round(v * 235);
      }
      lowCtx.putImageData(imgData, 0, 0);

      const hiCanvas = document.createElement('canvas');
      hiCanvas.width = Math.min(512, Math.max(128, outWidth));
      hiCanvas.height = Math.min(512, Math.max(128, outHeight));
      const hiCtx = hiCanvas.getContext('2d');
      if (!hiCtx) return undefined;
      hiCtx.imageSmoothingEnabled = true;
      hiCtx.imageSmoothingQuality = 'high';
      hiCtx.drawImage(lowCanvas, 0, 0, hiCanvas.width, hiCanvas.height);

      return hiCanvas.toDataURL('image/png');
    } catch {
      return undefined;
    } finally {
      convOutput?.dispose();
      gradsTensor?.dispose();
      heatmapTensor?.dispose();
    }
  }

  private async _ensureGradCamReady(metadata: ModelMetadata): Promise<void> {
    if (this.convExtractor && this.tailClassifier) return;
    if (this.gradCamLoadPromise) return this.gradCamLoadPromise;

    this.gradCamLoadPromise = (async () => {
      await this._initBackend();
      const classifierPath = metadata.classifierUrl ?? '/models/model.json';
      const loadedCls = await tf.loadLayersModel(classifierPath);
      this.classifierModel = loadedCls;
      this._setupGradCamSubmodels(loadedCls, metadata.lastConvLayerName);
    })().catch(() => {
      this.gradCamSupported = false;
    });
    return this.gradCamLoadPromise;
  }

  async classifyImage(
    img: HTMLImageElement,
    fileMeta: { name: string; size: number; type: string },
    options?: { computeGradCam?: boolean },
  ): Promise<InferenceResult> {
    const metadata = await this.ensureLoaded();
    if (!this.usingWorker && !this.classifierModel) {
      throw new Error('Classifier model is not initialized.');
    }

    const startTime = performance.now();
    const quality = analyzeImageQuality(img, {
      size: fileMeta.size,
      type: fileMeta.type,
    });

    const [height] = metadata.inputShape;
    const preprocessedDataUrl = createPreprocessedPreview(img, height);

    // Gate 1: Unsuitable image check
    if (quality.suitabilityStatus === 'unsuitable') {
      const emptyUncertainty = computeUncertainty([], quality);
      const totalMs = performance.now() - startTime;
      recordInferenceTelemetry({
        backend: this.activeBackend,
        stage1Ms: 0,
        totalMs,
        outcome: 'unsuitable_image',
      });
      return {
        id: generateRecordId('RL'),
        outcome: 'unsuitable_image',
        ricePresenceScore: 0,
        maxCosineSimilarity: 0,
        predictedVariety: null,
        scores: [],
        confidence: 0,
        uncertainty: {
          ...emptyUncertainty,
          requiresReview: true,
          reasons: quality.warnings,
        },
        quality,
        processingDurationMs: totalMs,
        modelVersion: metadata.modelVersion,
        backend: this.activeBackend,
        gradCamAvailable: false,
        preprocessedDataUrl,
        timestamp: new Date().toISOString(),
        fileName: fileMeta.name,
        warnings: quality.warnings,
      };
    }

    let inputTensor: tf.Tensor4D | null = null;
    let detTensor: tf.Tensor | null = null;
    let predTensor: tf.Tensor | null = null;
    let embTensor: tf.Tensor | null = null;

    try {
      const riceThreshold = metadata.ricePresenceThreshold ?? 0.65;
      const oodThreshold = metadata.oodCosineThreshold ?? 0.8243;
      const classes: RiceVariety[] = metadata.classes;

      let ricePresenceScore: number;
      let maxCosineSimilarity = -1;
      let energyScore: number | undefined;
      let calibratedProbs: number[] = [];
      let stage1Ms = 0;

      if (this.usingWorker) {
        const bitmap = await createImageBitmap(img);
        const wRes = await workerClient.classifyBitmap(bitmap);
        ricePresenceScore = readPresenceScore([wRes.ricePresenceScore]);
        maxCosineSimilarity = wRes.maxCosineSimilarity;
        energyScore = wRes.energyScore;
        calibratedProbs = wRes.calibratedProbs;
        stage1Ms = wRes.stage1Ms;
        this.activeBackend = `${wRes.backend} (worker)`;
      } else {
        inputTensor = this._preprocessImageToTensor(img, metadata.inputShape);

        // Gate 2: Dedicated Rice-Presence Detector
        const t1Start = performance.now();
        if (!this.detectorModel || !this.embeddingModel) throw new Error('Required recognition models unavailable.');
        detTensor = this.detectorModel.predict(inputTensor) as tf.Tensor;
        ricePresenceScore = readPresenceScore(await detTensor.data());
        stage1Ms = performance.now() - t1Start;

        if (ricePresenceScore >= riceThreshold) {
          const T = metadata.temperature ?? 0.6229;
          if (this.embeddingModel) {
            embTensor = this.embeddingModel.predict(inputTensor) as tf.Tensor;
            if (
              metadata.classCentroids &&
              metadata.classCentroids.length === classes.length
            ) {
              const rawEmb = await embTensor.data();
              validateEmbedding(rawEmb, metadata.classCentroids[0].length);
              const normEmb = l2Normalize(rawEmb as Float32Array);
              maxCosineSimilarity = -1;
              for (let c = 0; c < metadata.classCentroids.length; c++) {
                const sim = cosineDot(normEmb, metadata.classCentroids[c]);
                if (sim > maxCosineSimilarity) maxCosineSimilarity = sim;
              }
            }
            try {
              const predLayer = this.classifierModel!.getLayer('predictions');
              const weights = predLayer.getWeights();
              if (weights.length >= 2) {
                const logitsData = tf.tidy(() =>
                  (embTensor as tf.Tensor2D).matMul(weights[0] as tf.Tensor2D).add(weights[1]).dataSync(),
                );
                energyScore = computeFreeEnergy(logitsData, T);
                calibratedProbs = softmaxWithTemperature(logitsData, T);
              }
            } catch {
              // Fallback to softmax probabilities below
            }
          }

          if (calibratedProbs.length === 0) {
            predTensor = this.classifierModel!.predict(inputTensor) as tf.Tensor;
            const rawProbs = Array.from(await predTensor.data());
            validateProbabilities(rawProbs, classes.length);
            calibratedProbs = this._applyTemperatureCalibration(rawProbs, T);
          }
        }
      }

      if (ricePresenceScore < riceThreshold) {
        const emptyUncertainty = computeUncertainty([], quality);
        const msg = `No rice grain detected in frame (presence score ${(ricePresenceScore * 100).toFixed(1)}%).`;
        const totalMs = performance.now() - startTime;
        recordInferenceTelemetry({
          backend: this.activeBackend,
          stage1Ms,
          totalMs,
          outcome: 'no_rice_detected',
        });
        return {
          id: generateRecordId('RL'),
          outcome: 'no_rice_detected',
          ricePresenceScore,
          maxCosineSimilarity: 0,
          predictedVariety: null,
          scores: [],
          confidence: 0,
          uncertainty: {
            ...emptyUncertainty,
            requiresReview: true,
            reasons: [msg],
          },
          quality,
          processingDurationMs: totalMs,
          modelVersion: metadata.modelVersion,
          backend: this.activeBackend,
          gradCamAvailable: false,
          preprocessedDataUrl,
          timestamp: new Date().toISOString(),
          fileName: fileMeta.name,
          warnings: [msg],
        };
      }

      validateProbabilities(calibratedProbs, classes.length);
      validateOodOutput(maxCosineSimilarity, energyScore, metadata.energyThreshold);
      const scores: ClassScore[] = classes
        .map((variety, idx) => ({
          variety,
          probability: calibratedProbs[idx] ?? 0,
        }))
        .sort((a, b) => b.probability - a.probability);

      const topVariety = scores[0]?.variety ?? null;
      const topIdx = topVariety ? classes.indexOf(topVariety) : -1;
      const confidence = scores[0]?.probability ?? 0;

      const uncertainty = computeUncertainty(scores, quality, {
        confidenceThreshold: metadata.confidenceThreshold,
        marginThreshold: metadata.marginThreshold,
        entropyThreshold: metadata.entropyThreshold,
        temperature: metadata.temperature,
      });
      if (energyScore !== undefined) {
        uncertainty.energyScore = energyScore;
      }

      const dualGate = evaluateDualOodGate({
        maxCosineSimilarity,
        oodCosineThreshold: oodThreshold,
        energyScore,
        energyThreshold: metadata.energyThreshold,
        normalizedEntropy: uncertainty.normalizedEntropy,
        confidence,
      });

      let outcome: RecognitionOutcome = 'identified';
      const warnings = [...quality.warnings, ...uncertainty.reasons];

      if (dualGate.isUnknownOod) {
        outcome = 'unknown_variety';
        const oodDetails: string[] = [];
        if (dualGate.lowCosine) {
          oodDetails.push(`similarity ${maxCosineSimilarity.toFixed(2)} < ${oodThreshold.toFixed(2)}`);
        }
        if (dualGate.highEnergy && metadata.energyThreshold !== undefined && energyScore !== undefined) {
          oodDetails.push(`free energy ${energyScore.toFixed(2)} > ${metadata.energyThreshold.toFixed(2)}`);
        }
        warnings.unshift(
          `Input appears to be rice (${(ricePresenceScore * 100).toFixed(0)}%), but falls outside supported cultivar boundaries (${oodDetails.join(', ') || 'high entropy'}).`,
        );
      } else if (uncertainty.requiresReview) {
        outcome = 'uncertain';
      }

      let gradCamDataUrl: string | undefined;
      const wantGradCam = options?.computeGradCam !== false && outcome !== 'unknown_variety';
      if (wantGradCam && topIdx >= 0) {
        if (this.usingWorker) {
          await this._ensureGradCamReady(metadata);
          if (!inputTensor && this.convExtractor && this.tailClassifier) {
            inputTensor = this._preprocessImageToTensor(img, metadata.inputShape);
          }
        }
        if (inputTensor) {
          gradCamDataUrl = this._computeGradCamDataUrl(
            inputTensor,
            topIdx,
            img.naturalWidth,
            img.naturalHeight,
          );
        }
      }

      const totalMs = performance.now() - startTime;
      recordInferenceTelemetry({
        backend: this.activeBackend,
        stage1Ms,
        totalMs,
        outcome,
      });

      return {
        id: generateRecordId('RL'),
        outcome,
        ricePresenceScore,
        maxCosineSimilarity,
        energyScore,
        predictedVariety: outcome === 'unknown_variety' ? null : topVariety,
        scores,
        confidence,
        uncertainty,
        quality,
        processingDurationMs: totalMs,
        modelVersion: metadata.modelVersion,
        backend: this.activeBackend,
        gradCamAvailable: Boolean(gradCamDataUrl),
        gradCamDataUrl,
        preprocessedDataUrl,
        timestamp: new Date().toISOString(),
        fileName: fileMeta.name,
        warnings,
      };
    } catch (err) {
      recordInferenceTelemetry({
        backend: this.activeBackend,
        stage1Ms: 0,
        totalMs: performance.now() - startTime,
        outcome: 'error',
        error: err instanceof Error ? err.message : 'Inference error',
      });
      throw err;
    } finally {
      inputTensor?.dispose();
      detTensor?.dispose();
      predTensor?.dispose();
      embTensor?.dispose();
    }
  }

  dispose(): void {
    void workerClient.dispose();
    this.detectorModel?.dispose();
    this.convExtractor?.dispose();
    this.tailClassifier?.dispose();
    this.embeddingModel?.dispose();
    this.classifierModel?.dispose();
    this.detectorModel = null;
    this.convExtractor = null;
    this.tailClassifier = null;
    this.embeddingModel = null;
    this.classifierModel = null;
    this.usingWorker = false;
    this.gradCamLoadPromise = null;
    this.state = 'idle';
    this.loadPromise = null;
  }
}

function mapScientificHeatmapColor(t: number): [number, number, number] {
  const stops: Array<[number, number, number, number]> = [
    [0.0, 25, 60, 48],
    [0.35, 76, 138, 108],
    [0.65, 196, 165, 116],
    [0.85, 197, 139, 36],
    [1.0, 198, 66, 66],
  ];
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, r0, g0, b0] = stops[i];
    const [t1, r1, g1, b1] = stops[i + 1];
    if (t >= t0 && t <= t1) {
      const u = (t - t0) / (t1 - t0);
      return [
        Math.round(r0 + (r1 - r0) * u),
        Math.round(g0 + (g1 - g0) * u),
        Math.round(b0 + (b1 - b0) * u),
      ];
    }
  }
  return [198, 66, 66];
}

export const modelService = new RiceLensModelService();
