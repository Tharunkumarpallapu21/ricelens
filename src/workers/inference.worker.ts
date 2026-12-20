import * as tf from '@tensorflow/tfjs';
import { validateInferenceMetadata, readPresenceScore, validateProbabilities, validateEmbedding, validateOodOutput } from '@/utils/inferenceGuards';
import type { ModelMetadata } from '@/types/grainvision';
import { computeFreeEnergy, softmaxWithTemperature } from '@/utils/ood';

export type WorkerRequest =
  | { id: number; type: 'init'; metadataUrl?: string }
  | { id: number; type: 'classify'; bitmap: ImageBitmap }
  | { id: number; type: 'dispose' };

export type WorkerResponse =
  | { id: number; type: 'progress'; fraction: number; label: string }
  | { id: number; type: 'ready'; metadata: ModelMetadata; backend: string }
  | {
      id: number;
      type: 'result';
      ricePresenceScore: number;
      maxCosineSimilarity: number;
      energyScore?: number;
      calibratedProbs: number[];
      stage1Ms: number;
      totalMs: number;
      backend: string;
    }
  | { id: number; type: 'disposed' }
  | { id: number; type: 'error'; message: string };

let detectorModel: tf.LayersModel | null = null;
let classifierModel: tf.LayersModel | null = null;
let embeddingModel: tf.LayersModel | null = null;
let metadata: ModelMetadata | null = null;
let activeBackend = 'uninitialized';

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

function applyTemperatureCalibration(probs: number[], temperature: number): number[] {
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

async function initBackend(): Promise<string> {
  try {
    await tf.setBackend('webgl');
    await tf.ready();
    activeBackend = tf.getBackend();
    return activeBackend;
  } catch {
    await tf.setBackend('cpu');
    await tf.ready();
    activeBackend = tf.getBackend();
    return activeBackend;
  }
}

function bitmapToTensor(
  bitmap: ImageBitmap,
  inputShape: [number, number, number],
  divisor: number,
): tf.Tensor4D {
  const [height, width] = inputShape;
  const canvas = new OffscreenCanvas(width, height);
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Could not acquire OffscreenCanvas 2D context in worker.');
  }
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bitmap, 0, 0, width, height);

  const imgData = ctx.getImageData(0, 0, width, height).data;
  const rgb = new Float32Array(width * height * 3);
  for (let i = 0, j = 0; i < imgData.length; i += 4, j += 3) {
    rgb[j] = imgData[i] / divisor;
    rgb[j + 1] = imgData[i + 1] / divisor;
    rgb[j + 2] = imgData[i + 2] / divisor;
  }
  return tf.tensor4d(rgb, [1, height, width, 3]);
}

function post(msg: WorkerResponse): void {
  self.postMessage(msg);
}

async function handleInit(id: number, metadataUrl = '/models/metadata.json'): Promise<void> {
  if (detectorModel && classifierModel && embeddingModel && metadata) {
    post({ id, type: 'ready', metadata, backend: activeBackend });
    return;
  }

  post({ id, type: 'progress', fraction: 0.08, label: 'Initializing worker runtime' });
  await initBackend();

  post({ id, type: 'progress', fraction: 0.16, label: 'Fetching model metadata' });
  const metaResp = await fetch(metadataUrl, { cache: 'no-cache' });
  if (!metaResp.ok) {
    throw new Error(`Model metadata unavailable (HTTP ${metaResp.status}).`);
  }
  const loadedMeta = (await metaResp.json()) as ModelMetadata;
  validateInferenceMetadata(loadedMeta);

  if (loadedMeta.detectorUrl) {
    post({ id, type: 'progress', fraction: 0.28, label: 'Loading rice-presence detector' });
    detectorModel = await tf.loadLayersModel(loadedMeta.detectorUrl);
  }

  const classifierPath = loadedMeta.classifierUrl ?? '/models/model.json';
  post({ id, type: 'progress', fraction: 0.45, label: 'Loading variety classifier' });
  classifierModel = await tf.loadLayersModel(classifierPath, {
    onProgress: (fraction) => {
      post({
        id,
        type: 'progress',
        fraction: 0.45 + fraction * 0.42,
        label: `Loading classifier (${Math.round(fraction * 100)}%)`,
      });
    },
  });

  if (loadedMeta.embeddingLayerName) {
    try {
      const embLayer = classifierModel.getLayer(loadedMeta.embeddingLayerName);
      embeddingModel = tf.model({
        inputs: classifierModel.inputs,
        outputs: embLayer.output as tf.SymbolicTensor,
      });
    } catch {
      embeddingModel = null;
    }
  }

  if (!detectorModel || !embeddingModel) throw new Error('Required recognition models unavailable.');
  post({ id, type: 'progress', fraction: 0.92, label: 'Warming up neural graphs' });
  const [h, w, c] = loadedMeta.inputShape;
  tf.tidy(() => {
    const dummy = tf.zeros([1, h, w, c]);
    if (detectorModel) {
      readPresenceScore((detectorModel.predict(dummy) as tf.Tensor).dataSync());
    }
    validateProbabilities((classifierModel!.predict(dummy) as tf.Tensor).dataSync(), loadedMeta.classes.length);
  });

  metadata = loadedMeta;
  post({ id, type: 'progress', fraction: 1, label: 'Models ready' });
  post({ id, type: 'ready', metadata: loadedMeta, backend: activeBackend });
}

async function handleClassify(id: number, bitmap: ImageBitmap): Promise<void> {
  if (!classifierModel || !detectorModel || !embeddingModel || !metadata) {
    bitmap.close();
    throw new Error('Worker models are not initialized.');
  }

  const t0 = performance.now();
  let inputTensor: tf.Tensor4D | null = null;
  let detTensor: tf.Tensor | null = null;
  let predTensor: tf.Tensor | null = null;
  let embTensor: tf.Tensor | null = null;

  try {
    const divisor = metadata.pixelNormalization?.divisor ?? 255;
    inputTensor = bitmapToTensor(bitmap, metadata.inputShape, divisor);

    // Stage 1: Dedicated Rice-Presence Detector
    const riceThreshold = metadata.ricePresenceThreshold ?? 0.65;
    detTensor = detectorModel.predict(inputTensor) as tf.Tensor;
    const ricePresenceScore = readPresenceScore(await detTensor.data());
    const stage1Ms = performance.now() - t0;

    if (ricePresenceScore < riceThreshold) {
      post({
        id,
        type: 'result',
        ricePresenceScore,
        maxCosineSimilarity: 0,
        calibratedProbs: [],
        stage1Ms,
        totalMs: performance.now() - t0,
        backend: activeBackend,
      });
      return;
    }

    // Stage 2: Embedding + Pre-Softmax Logits + Energy Score + Cosine-Similarity OOD
    const T = metadata.temperature ?? 0.6229;
    let maxCosineSimilarity = -1;
    let energyScore: number | undefined;
    let calibratedProbs: number[] | null = null;

    if (embeddingModel) {
      embTensor = embeddingModel.predict(inputTensor) as tf.Tensor;

      // Cosine similarity against 256-D class centroids
      if (
        metadata.classCentroids &&
        metadata.classCentroids.length === metadata.classes.length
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

      // Extract exact pre-softmax logits from final Dense layer ('predictions')
      try {
        const predLayer = classifierModel.getLayer('predictions');
        const weights = predLayer.getWeights();
        if (weights.length >= 2) {
          const logitsData = tf.tidy(() =>
            (embTensor as tf.Tensor2D).matMul(weights[0] as tf.Tensor2D).add(weights[1]).dataSync(),
          );
          energyScore = computeFreeEnergy(logitsData, T);
          calibratedProbs = softmaxWithTemperature(logitsData, T);
        }
      } catch {
        // Fallback below uses softmax probabilities if layer weights cannot be read
      }
    }

    if (!calibratedProbs) {
      predTensor = classifierModel.predict(inputTensor) as tf.Tensor;
      const rawProbs = Array.from(await predTensor.data());
      validateProbabilities(rawProbs, metadata.classes.length);
      calibratedProbs = applyTemperatureCalibration(rawProbs, T);
    }

    validateProbabilities(calibratedProbs, metadata.classes.length);
    validateOodOutput(maxCosineSimilarity, energyScore, metadata.energyThreshold);
    post({
      id,
      type: 'result',
      ricePresenceScore,
      maxCosineSimilarity,
      energyScore,
      calibratedProbs,
      stage1Ms,
      totalMs: performance.now() - t0,
      backend: activeBackend,
    });
  } finally {
    bitmap.close();
    inputTensor?.dispose();
    detTensor?.dispose();
    predTensor?.dispose();
    embTensor?.dispose();
  }
}

function handleDispose(id: number): void {
  detectorModel?.dispose();
  embeddingModel?.dispose();
  classifierModel?.dispose();
  detectorModel = null;
  embeddingModel = null;
  classifierModel = null;
  metadata = null;
  activeBackend = 'uninitialized';
  post({ id, type: 'disposed' });
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  try {
    if (msg.type === 'init') {
      await handleInit(msg.id, msg.metadataUrl);
    } else if (msg.type === 'classify') {
      await handleClassify(msg.id, msg.bitmap);
    } else if (msg.type === 'dispose') {
      handleDispose(msg.id);
    }
  } catch (err) {
    post({
      id: msg.id,
      type: 'error',
      message: err instanceof Error ? err.message : 'Worker inference failed.',
    });
  }
};
