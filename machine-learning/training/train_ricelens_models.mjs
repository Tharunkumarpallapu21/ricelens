/**
 * RiceLens — Two-Stage Browser-Native Training Pipeline (TensorFlow.js WebGL).
 *
 * Stage 1: Dedicated Rice-Presence Binary Detector (Rice vs. Non-Rice).
 * Stage 2: Multi-Variety Rice Classifier (~95-100+ classes) with 256-D embedding
 *          centroids for Open-Set Unknown-Variety Rejection + Temperature Scaling.
 *
 * Run:
 *   node machine-learning/training/train_ricelens_models.mjs
 */

import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { chromium } from '@playwright/test';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PROJECT_ROOT = path.resolve(__dirname, '..', '..');
const ARTIFACTS_DIR = path.join(PROJECT_ROOT, 'machine-learning', 'artifacts');
const PACKED_CLS_DIR = path.join(ARTIFACTS_DIR, 'packed_classifier');
const PACKED_DET_DIR = path.join(ARTIFACTS_DIR, 'packed_detector');
const PACKED_OOD_DIR = path.join(ARTIFACTS_DIR, 'packed_ood');
const PUBLIC_MODELS_DIR = path.join(PROJECT_ROOT, 'public', 'models');
const DETECTOR_OUT_DIR = path.join(PUBLIC_MODELS_DIR, 'detector');
const CLASSIFIER_OUT_DIR = path.join(PUBLIC_MODELS_DIR, 'classifier');
const PUBLIC_RESEARCH_DIR = path.join(PROJECT_ROOT, 'public', 'research');
const TFJS_BUNDLE_PATH = path.join(
  PROJECT_ROOT,
  'node_modules',
  '@tensorflow',
  'tfjs',
  'dist',
  'tf.min.js',
);

const MODEL_VERSION = 'ricelens-v2.1.0';
const SEED = 42;
const LABEL_SMOOTHING = Number(
  process.argv.find((a) => a.startsWith('--label-smoothing='))?.split('=')[1] ?? 0.1,
);
const QUANTIZE_FLOAT16 = process.argv.includes('--quantize=float16');

function findSystemChrome() {
  const candidates = [
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
  ];
  return candidates.find((p) => fs.existsSync(p));
}

function buildTrainerHtml() {
  return `<!doctype html>
<html>
<head><meta charset="utf-8"><title>RiceLens Trainer</title></head>
<body>
<pre id="log">Initializing...</pre>
<script src="/tf.min.js"></script>
<script>
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function log(msg) {
  console.log('[RICELENS]', msg);
}

function arrayBufferToBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function float32ToFloat16Bits(val) {
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  f32[0] = val;
  const x = u32[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x800000) >>> (1 - exp);
    return sign | (mant >>> 13);
  }
  if (exp >= 31) return sign | 0x7c00;
  return sign | (exp << 10) | (mant >>> 13);
}

/**
 * Grain-safe augmentation: discrete 90/180/270 rotation, H/V flips, light zoom crop (0.92..1.0),
 * and mild luminance scaling (0.94..1.06). Avoids hue/color jitter to preserve chalkiness cues.
 */
function fillAugBatch(u8Src, labelsSrc, indices, start, count, H, W, C, rng) {
  const stride = H * W * C;
  const xArr = new Float32Array(count * stride);
  const yArr = new Float32Array(count);
  for (let b = 0; b < count; b++) {
    const idx = indices[start + b];
    yArr[b] = labelsSrc[idx];
    const base = idx * stride;
    const dstBase = b * stride;
    const flipH = rng() < 0.5;
    const flipV = rng() < 0.5;
    const rot90 = Math.floor(rng() * 4);
    const zoom = rng() < 0.5 ? 0.92 + rng() * 0.08 : 1.0;
    const offY = zoom < 1 ? Math.floor(rng() * (1 - zoom) * H) : 0;
    const offX = zoom < 1 ? Math.floor(rng() * (1 - zoom) * W) : 0;
    const bright = rng() < 0.5 ? 0.94 + rng() * 0.12 : 1.0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        let cy = Math.min(H - 1, Math.floor(offY + y * zoom));
        let cx = Math.min(W - 1, Math.floor(offX + x * zoom));
        if (rot90 === 1) { const t = cy; cy = cx; cx = H - 1 - t; }
        else if (rot90 === 2) { cy = H - 1 - cy; cx = W - 1 - cx; }
        else if (rot90 === 3) { const t = cy; cy = W - 1 - cx; cx = t; }
        const sy = flipV ? (H - 1 - cy) : cy;
        const sx = flipH ? (W - 1 - cx) : cx;
        const sOff = base + (sy * W + sx) * 3;
        const dOff = dstBase + (y * W + x) * 3;
        let r = (u8Src[sOff] / 255) * bright;
        let g = (u8Src[sOff + 1] / 255) * bright;
        let bl = (u8Src[sOff + 2] / 255) * bright;
        xArr[dOff] = r < 0 ? 0 : (r > 1 ? 1 : r);
        xArr[dOff + 1] = g < 0 ? 0 : (g > 1 ? 1 : g);
        xArr[dOff + 2] = bl < 0 ? 0 : (bl > 1 ? 1 : bl);
      }
    }
  }
  return { xArr, yArr };
}

function fillPlainBatch(u8Src, start, count, stride) {
  const xArr = new Float32Array(count * stride);
  for (let b = 0; b < count; b++) {
    const base = (start + b) * stride;
    const dstBase = b * stride;
    for (let i = 0; i < stride; i++) xArr[dstBase + i] = u8Src[base + i] / 255;
  }
  return xArr;
}

async function saveModelToObj(model, quantizeFloat16 = false) {
  let saved = null;
  await model.save(tf.io.withSaveHandler(async (artifacts) => {
    saved = artifacts;
    return {
      modelArtifactsInfo: {
        dateSaved: new Date(),
        modelTopologyType: 'JSON',
        weightDataBytes: artifacts.weightData.byteLength,
      },
    };
  }));

  let weightData = saved.weightData;
  let weightSpecs = saved.weightSpecs;
  if (quantizeFloat16) {
    const f32 = new Float32Array(weightData);
    const u16 = new Uint16Array(f32.length);
    for (let i = 0; i < f32.length; i++) u16[i] = float32ToFloat16Bits(f32[i]);
    weightData = u16.buffer;
    weightSpecs = saved.weightSpecs.map((spec) => ({
      ...spec,
      quantization: { dtype: 'float16', originalDtype: spec.dtype || 'float32' },
    }));
  }

  return {
    modelJson: JSON.stringify({
      format: 'layers-model',
      generatedBy: 'TensorFlow.js tfjs-layers v' + tf.version.tfjs,
      convertedBy: quantizeFloat16 ? 'ricelens-float16-quantizer' : null,
      modelTopology: saved.modelTopology,
      weightsManifest: [{ paths: ['group1-shard1of1.bin'], weights: weightSpecs }],
    }),
    weightsBase64: arrayBufferToBase64(weightData),
    weightBytes: weightData.byteLength,
  };
}

function applyTemperature(probsMatrix, T) {
  return probsMatrix.map((row) => {
    const logits = row.map((p) => Math.log(Math.max(1e-12, p)) / T);
    const maxL = Math.max(...logits);
    const exps = logits.map((z) => Math.exp(z - maxL));
    const s = exps.reduce((a, b) => a + b, 0);
    return exps.map((e) => e / s);
  });
}

function computeNll(probsMatrix, labels) {
  let total = 0;
  for (let i = 0; i < labels.length; i++) {
    total += -Math.log(Math.max(1e-12, Math.min(1, probsMatrix[i][labels[i]])));
  }
  return total / Math.max(1, labels.length);
}

function fitTemperature(valProbs, valLabels) {
  let a = 0.4, b = 4.0;
  const phi = (Math.sqrt(5) - 1) / 2;
  let c = b - phi * (b - a);
  let d = a + phi * (b - a);
  let fc = computeNll(applyTemperature(valProbs, c), valLabels);
  let fd = computeNll(applyTemperature(valProbs, d), valLabels);
  for (let i = 0; i < 28; i++) {
    if (fc < fd) {
      b = d; d = c; fd = fc;
      c = b - phi * (b - a);
      fc = computeNll(applyTemperature(valProbs, c), valLabels);
    } else {
      a = c; c = d; fc = fd;
      d = a + phi * (b - a);
      fd = computeNll(applyTemperature(valProbs, d), valLabels);
    }
  }
  return (a + b) / 2;
}

function normalizeVec(v) {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  const n = Math.sqrt(s) || 1;
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] / n;
  return out;
}

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

window.runAllTraining = async function () {
  try {
    await tf.setBackend('webgl');
    await tf.ready();
  } catch (e) {
    await tf.setBackend('cpu');
    await tf.ready();
  }
  const backend = tf.getBackend();
  log('Backend: ' + backend + ' | TF.js ' + tf.version.tfjs);

  // =========================================================================
  // STAGE 1: DEDICATED RICE-PRESENCE DETECTOR (Rice vs. Non-Rice)
  // =========================================================================
  const detMeta = await (await fetch('/det/meta.json')).json();
  const [dTrXBuf, dTrYBuf, dVaXBuf, dVaYBuf, dTeXBuf, dTeYBuf] = await Promise.all([
    fetch('/det/train_x.bin').then((r) => r.arrayBuffer()),
    fetch('/det/train_y.bin').then((r) => r.arrayBuffer()),
    fetch('/det/val_x.bin').then((r) => r.arrayBuffer()),
    fetch('/det/val_y.bin').then((r) => r.arrayBuffer()),
    fetch('/det/test_x.bin').then((r) => r.arrayBuffer()),
    fetch('/det/test_y.bin').then((r) => r.arrayBuffer()),
  ]);
  const dTrX = new Uint8Array(dTrXBuf), dTrY = new Uint8Array(dTrYBuf);
  const dVaX = new Uint8Array(dVaXBuf), dVaY = new Uint8Array(dVaYBuf);
  const dTeX = new Uint8Array(dTeXBuf), dTeY = new Uint8Array(dTeYBuf);
  const H = detMeta.imgSize, W = detMeta.imgSize, C = detMeta.channels, stride = H * W * C;
  log('Detector splits: train=' + dTrY.length + ' val=' + dVaY.length + ' test=' + dTeY.length);

  const detModel = tf.sequential({ name: 'ricelens_presence_detector' });
  detModel.add(tf.layers.conv2d({ inputShape: [H, W, C], filters: 16, kernelSize: 3, padding: 'same', activation: 'relu' }));
  detModel.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  detModel.add(tf.layers.conv2d({ filters: 32, kernelSize: 3, padding: 'same', activation: 'relu' }));
  detModel.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  detModel.add(tf.layers.conv2d({ filters: 64, kernelSize: 3, padding: 'same', activation: 'relu' }));
  detModel.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  detModel.add(tf.layers.conv2d({ filters: 96, kernelSize: 3, padding: 'same', activation: 'relu' }));
  detModel.add(tf.layers.globalAveragePooling2d({}));
  detModel.add(tf.layers.dropout({ rate: 0.3 }));
  detModel.add(tf.layers.dense({ units: 64, activation: 'relu' }));
  detModel.add(tf.layers.dense({ units: 1, activation: 'sigmoid' }));
  detModel.compile({ optimizer: tf.train.adam(1e-3), loss: 'binaryCrossentropy', metrics: ['accuracy'] });

  const rng1 = mulberry32(42);
  const dIndices = Array.from({ length: dTrY.length }, (_, i) => i);
  let bestDetLoss = Infinity;
  let bestDetWeights = null;
  const detEpochs = 6;

  for (let ep = 1; ep <= detEpochs; ep++) {
    for (let i = dTrY.length - 1; i > 0; i--) {
      const j = Math.floor(rng1() * (i + 1));
      const tmp = dIndices[i]; dIndices[i] = dIndices[j]; dIndices[j] = tmp;
    }
    for (let s = 0; s < dTrY.length; s += 64) {
      const cnt = Math.min(64, dTrY.length - s);
      const { xArr, yArr } = fillAugBatch(dTrX, dTrY, dIndices, s, cnt, H, W, C, rng1);
      const tx = tf.tensor4d(xArr, [cnt, H, W, C]);
      const ty = tf.tensor2d(yArr, [cnt, 1]);
      await detModel.trainOnBatch(tx, ty);
      tx.dispose(); ty.dispose();
    }
    // Validate
    let valLoss = 0, valCorrect = 0;
    for (let s = 0; s < dVaY.length; s += 64) {
      const cnt = Math.min(64, dVaY.length - s);
      const xArr = fillPlainBatch(dVaX, s, cnt, stride);
      const probs = tf.tidy(() => detModel.predict(tf.tensor4d(xArr, [cnt, H, W, C])).dataSync());
      for (let b = 0; b < cnt; b++) {
        const p = Math.max(1e-7, Math.min(1 - 1e-7, probs[b]));
        const y = dVaY[s + b];
        valLoss += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
        if ((p >= 0.5 ? 1 : 0) === y) valCorrect++;
      }
    }
    valLoss /= dVaY.length;
    log('Detector Epoch ' + ep + '/' + detEpochs + ' | val_loss=' + valLoss.toFixed(4) + ' val_acc=' + ((valCorrect / dVaY.length) * 100).toFixed(2) + '%');
    if (valLoss < bestDetLoss) {
      bestDetLoss = valLoss;
      if (bestDetWeights) bestDetWeights.forEach((w) => w.dispose());
      bestDetWeights = detModel.getWeights().map((w) => w.clone());
    }
  }
  if (bestDetWeights) {
    detModel.setWeights(bestDetWeights);
    bestDetWeights.forEach((w) => w.dispose());
  }

  // Evaluate Detector on held-out Test split
  const detTestProbs = [];
  for (let s = 0; s < dTeY.length; s += 64) {
    const cnt = Math.min(64, dTeY.length - s);
    const xArr = fillPlainBatch(dTeX, s, cnt, stride);
    const probs = tf.tidy(() => detModel.predict(tf.tensor4d(xArr, [cnt, H, W, C])).dataSync());
    for (let b = 0; b < cnt; b++) detTestProbs.push(probs[b]);
  }
  const detThreshold = 0.65;
  let tp = 0, fp = 0, tn = 0, fn = 0;
  for (let i = 0; i < dTeY.length; i++) {
    const pred = detTestProbs[i] >= detThreshold ? 1 : 0;
    const y = dTeY[i];
    if (pred === 1 && y === 1) tp++;
    else if (pred === 1 && y === 0) fp++;
    else if (pred === 0 && y === 0) tn++;
    else fn++;
  }
  const detAcc = (tp + tn) / dTeY.length;
  const detFar = fp / Math.max(1, fp + tn); // Non-rice falsely accepted as rice
  const detFrr = fn / Math.max(1, fn + tp); // Real rice falsely rejected
  log('DETECTOR TEST (th=' + detThreshold + ') | acc=' + (detAcc * 100).toFixed(2) + '% FAR=' + (detFar * 100).toFixed(2) + '% FRR=' + (detFrr * 100).toFixed(2) + '%');

  const detectorArtifact = await saveModelToObj(detModel);
  detModel.dispose();

  // =========================================================================
  // STAGE 2: MULTI-VARIETY CLASSIFIER + 256-D EMBEDDING CENTROIDS
  // =========================================================================
  const clsMeta = await (await fetch('/cls/meta.json')).json();
  const numClasses = clsMeta.numClasses;
  const [cTrXBuf, cTrYBuf, cVaXBuf, cVaYBuf, cTeXBuf, cTeYBuf] = await Promise.all([
    fetch('/cls/train_x.bin').then((r) => r.arrayBuffer()),
    fetch('/cls/train_y.bin').then((r) => r.arrayBuffer()),
    fetch('/cls/val_x.bin').then((r) => r.arrayBuffer()),
    fetch('/cls/val_y.bin').then((r) => r.arrayBuffer()),
    fetch('/cls/test_x.bin').then((r) => r.arrayBuffer()),
    fetch('/cls/test_y.bin').then((r) => r.arrayBuffer()),
  ]);
  const cTrX = new Uint8Array(cTrXBuf), cTrY = new Uint16Array(cTrYBuf);
  const cVaX = new Uint8Array(cVaXBuf), cVaY = new Uint16Array(cVaYBuf);
  const cTeX = new Uint8Array(cTeXBuf), cTeY = new Uint16Array(cTeYBuf);
  log('Classifier splits: classes=' + numClasses + ' train=' + cTrY.length + ' val=' + cVaY.length + ' test=' + cTeY.length);

  const clsModel = tf.sequential({ name: 'ricelens_variety_classifier' });
  clsModel.add(tf.layers.conv2d({ inputShape: [H, W, C], filters: 24, kernelSize: 3, padding: 'same', activation: 'relu', name: 'conv1' }));
  clsModel.add(tf.layers.maxPooling2d({ poolSize: 2, name: 'pool1' }));
  clsModel.add(tf.layers.conv2d({ filters: 48, kernelSize: 3, padding: 'same', activation: 'relu', name: 'conv2' }));
  clsModel.add(tf.layers.maxPooling2d({ poolSize: 2, name: 'pool2' }));
  clsModel.add(tf.layers.conv2d({ filters: 96, kernelSize: 3, padding: 'same', activation: 'relu', name: 'conv3' }));
  clsModel.add(tf.layers.maxPooling2d({ poolSize: 2, name: 'pool3' }));
  clsModel.add(tf.layers.conv2d({ filters: 192, kernelSize: 3, padding: 'same', activation: 'relu', name: 'last_conv' }));
  clsModel.add(tf.layers.globalAveragePooling2d({ name: 'gap' }));
  clsModel.add(tf.layers.dropout({ rate: 0.25, name: 'dropout1' }));
  clsModel.add(tf.layers.dense({ units: 256, activation: 'relu', name: 'embedding' }));
  clsModel.add(tf.layers.dropout({ rate: 0.20, name: 'dropout2' }));
  clsModel.add(tf.layers.dense({ units: numClasses, activation: 'softmax', name: 'predictions' }));

  const clsOpt = tf.train.adam(1.5e-3);
  const labelSmoothing = ${LABEL_SMOOTHING};
  clsModel.compile({ optimizer: clsOpt, loss: 'categoricalCrossentropy', metrics: ['accuracy'] });
  const clsParamCount = clsModel.countParams();
  log('Classifier params: ' + clsParamCount);

  const rng2 = mulberry32(42);
  const cIndices = Array.from({ length: cTrY.length }, (_, i) => i);
  const clsEpochs = 15;
  let bestClsLoss = Infinity;
  let bestClsEpoch = 0;
  let bestClsWeights = null;
  const clsHistory = [];

  async function predictClsAll(u8Src, totalCount, modelToUse) {
    const probs = [];
    for (let s = 0; s < totalCount; s += 64) {
      const cnt = Math.min(64, totalCount - s);
      const xArr = fillPlainBatch(u8Src, s, cnt, stride);
      const data = tf.tidy(() => modelToUse.predict(tf.tensor4d(xArr, [cnt, H, W, C])).dataSync());
      for (let b = 0; b < cnt; b++) {
        probs.push(Array.from(data.subarray(b * numClasses, (b + 1) * numClasses)));
      }
    }
    return probs;
  }

  for (let ep = 1; ep <= clsEpochs; ep++) {
    for (let i = cTrY.length - 1; i > 0; i--) {
      const j = Math.floor(rng2() * (i + 1));
      const tmp = cIndices[i]; cIndices[i] = cIndices[j]; cIndices[j] = tmp;
    }
    let lr = 1.5e-3;
    if (ep > 7) lr = 7e-4;
    if (ep > 11) lr = 3e-4;
    if (clsOpt.learningRate !== undefined) clsOpt.learningRate = lr;

    let trLossSum = 0, trAccSum = 0, batches = 0;
    for (let s = 0; s < cTrY.length; s += 96) {
      const cnt = Math.min(96, cTrY.length - s);
      const { xArr, yArr } = fillAugBatch(cTrX, cTrY, cIndices, s, cnt, H, W, C, rng2);
      const tx = tf.tensor4d(xArr, [cnt, H, W, C]);
      const smoothOff = labelSmoothing / numClasses;
      const smoothOn = 1 - labelSmoothing + smoothOff;
      const ySmooth = new Float32Array(cnt * numClasses);
      ySmooth.fill(smoothOff);
      for (let b = 0; b < cnt; b++) ySmooth[b * numClasses + yArr[b]] = smoothOn;
      const ty = tf.tensor2d(ySmooth, [cnt, numClasses]);
      const res = await clsModel.trainOnBatch(tx, ty);
      tx.dispose(); ty.dispose();
      trLossSum += Array.isArray(res) ? res[0] : res;
      trAccSum += Array.isArray(res) ? res[1] : 0;
      batches++;
    }

    const valProbs = await predictClsAll(cVaX, cVaY.length, clsModel);
    const valLoss = computeNll(valProbs, cVaY);
    let valCorrect = 0;
    for (let i = 0; i < cVaY.length; i++) {
      let pred = 0;
      for (let k = 1; k < numClasses; k++) if (valProbs[i][k] > valProbs[i][pred]) pred = k;
      if (pred === cVaY[i]) valCorrect++;
    }
    const valAcc = valCorrect / cVaY.length;
    clsHistory.push({
      epoch: ep,
      trainLoss: Number((trLossSum / batches).toFixed(5)),
      valLoss: Number(valLoss.toFixed(5)),
      trainAccuracy: Number((trAccSum / batches).toFixed(5)),
      valAccuracy: Number(valAcc.toFixed(5)),
      learningRate: lr,
    });
    log(
      'Classifier Epoch ' + ep + '/' + clsEpochs +
      ' | loss=' + (trLossSum / batches).toFixed(4) + ' acc=' + ((trAccSum / batches) * 100).toFixed(2) + '%' +
      ' | val_loss=' + valLoss.toFixed(4) + ' val_acc=' + (valAcc * 100).toFixed(2) + '%'
    );
    if (valLoss < bestClsLoss) {
      bestClsLoss = valLoss;
      bestClsEpoch = ep;
      if (bestClsWeights) bestClsWeights.forEach((w) => w.dispose());
      bestClsWeights = clsModel.getWeights().map((w) => w.clone());
    }
  }

  if (bestClsWeights) {
    clsModel.setWeights(bestClsWeights);
    bestClsWeights.forEach((w) => w.dispose());
  }

  // Save Stage 2 Classifier weights BEFORE creating shared embModel
  const classifierArtifact = await saveModelToObj(clsModel, ${QUANTIZE_FLOAT16});

  // Temperature calibration
  const bestValProbs = await predictClsAll(cVaX, cVaY.length, clsModel);
  const temperature = fitTemperature(bestValProbs, cVaY);
  log('Fitted temperature T=' + temperature.toFixed(4));

  // Build Embedding Extractor for Open-Set Class Centroids
  const embLayer = clsModel.getLayer('embedding');
  const embModel = tf.model({ inputs: clsModel.inputs, outputs: embLayer.output });
  const embDim = 256;

  async function extractEmbeddings(u8Src, totalCount) {
    const out = [];
    for (let s = 0; s < totalCount; s += 64) {
      const cnt = Math.min(64, totalCount - s);
      const xArr = fillPlainBatch(u8Src, s, cnt, stride);
      const data = tf.tidy(() => embModel.predict(tf.tensor4d(xArr, [cnt, H, W, C])).dataSync());
      for (let b = 0; b < cnt; b++) {
        out.push(normalizeVec(data.subarray(b * embDim, (b + 1) * embDim)));
      }
    }
    return out;
  }

  // Compute class centroids on training split
  const trainEmbs = await extractEmbeddings(cTrX, cTrY.length);
  const centroidSums = Array.from({ length: numClasses }, () => new Float64Array(embDim));
  const centroidCounts = new Int32Array(numClasses);
  for (let i = 0; i < cTrY.length; i++) {
    const cls = cTrY[i];
    const e = trainEmbs[i];
    for (let d = 0; d < embDim; d++) centroidSums[cls][d] += e[d];
    centroidCounts[cls]++;
  }
  const centroids = centroidSums.map((sumVec, c) => {
    const norm = normalizeVec(sumVec);
    return Array.from(norm).map((v) => Number(v.toFixed(5)));
  });

  // Calibrate OOD cosine-similarity threshold on validation in-distribution samples (5th percentile)
  const valEmbs = await extractEmbeddings(cVaX, cVaY.length);
  const valMaxSims = valEmbs.map((e) => {
    let best = -1;
    for (let c = 0; c < numClasses; c++) {
      const sim = dot(e, centroids[c]);
      if (sim > best) best = sim;
    }
    return best;
  });
  const sortedValSims = [...valMaxSims].sort((a, b) => a - b);
  const oodCosineThreshold = Number(sortedValSims[Math.floor(sortedValSims.length * 0.05)].toFixed(4));
  log('Calibrated OOD cosine similarity threshold (val 5th pct): ' + oodCosineThreshold);

  /**
   * Energy-based OOD threshold calibration:
   *   E(x; T) = -T * logSumExp(logits / T)
   * Higher free energy indicates lower density under the in-distribution classifier.
   * Calibrate at the 95th percentile of validation in-distribution energies (5% FPR).
   */
  let energyThreshold;
  try {
    const predWeights = clsModel.getLayer('predictions').getWeights();
    if (predWeights.length >= 2) {
      const valEnergies = [];
      for (let s = 0; s < cVaY.length; s += 64) {
        const cnt = Math.min(64, cVaY.length - s);
        const xArr = fillPlainBatch(cVaX, s, cnt, stride);
        const logitsBatch = tf.tidy(() => {
          const emb = embModel.predict(tf.tensor4d(xArr, [cnt, H, W, C]));
          return emb.matMul(predWeights[0]).add(predWeights[1]).dataSync();
        });
        for (let b = 0; b < cnt; b++) {
          let maxS = -Infinity;
          const off = b * numClasses;
          for (let k = 0; k < numClasses; k++) {
            const v = logitsBatch[off + k] / temperature;
            if (v > maxS) maxS = v;
          }
          let sumE = 0;
          for (let k = 0; k < numClasses; k++) {
            sumE += Math.exp(logitsBatch[off + k] / temperature - maxS);
          }
          valEnergies.push(-temperature * (maxS + Math.log(Math.max(sumE, 1e-30))));
        }
      }
      valEnergies.sort((a, b) => a - b);
      energyThreshold = Number(valEnergies[Math.floor(valEnergies.length * 0.95)].toFixed(4));
      log('Calibrated OOD energy threshold (val 95th pct): ' + energyThreshold);
    }
  } catch (err) {
    log('Energy threshold calibration skipped: ' + err.message);
  }

  // Test Set Evaluation (Top-1, Top-5, Macro/Weighted F1, Per-class, Latency)
  const rawTestProbs = await predictClsAll(cTeX, cTeY.length, clsModel);
  const calTestProbs = applyTemperature(rawTestProbs, temperature);
  const testEmbs = await extractEmbeddings(cTeX, cTeY.length);

  let top1Correct = 0, top5Correct = 0;
  const tpArr = new Int32Array(numClasses);
  const fpArr = new Int32Array(numClasses);
  const fnArr = new Int32Array(numClasses);
  const supArr = new Int32Array(numClasses);
  let testInDistAccepted = 0;

  for (let i = 0; i < cTeY.length; i++) {
    const y = cTeY[i];
    supArr[y]++;
    const row = calTestProbs[i];
    const ranked = row.map((p, idx) => ({ idx, p })).sort((a, b) => b.p - a.p);
    const pred = ranked[0].idx;
    if (pred === y) {
      top1Correct++;
      tpArr[y]++;
    } else {
      fpArr[pred]++;
      fnArr[y]++;
    }
    if (ranked.slice(0, 5).some((r) => r.idx === y)) top5Correct++;

    let maxSim = -1;
    for (let c = 0; c < numClasses; c++) {
      const sim = dot(testEmbs[i], centroids[c]);
      if (sim > maxSim) maxSim = sim;
    }
    if (maxSim >= oodCosineThreshold) testInDistAccepted++;
  }

  let sumP = 0, sumR = 0, sumF1 = 0, sumWF1 = 0;
  const perClass = [];
  for (let c = 0; c < numClasses; c++) {
    const tpC = tpArr[c];
    const p = tpC + fpArr[c] > 0 ? tpC / (tpC + fpArr[c]) : 0;
    const r = supArr[c] > 0 ? tpC / supArr[c] : 0;
    const f1 = p + r > 0 ? (2 * p * r) / (p + r) : 0;
    sumP += p; sumR += r; sumF1 += f1; sumWF1 += f1 * supArr[c];
    perClass.push({
      variety: clsMeta.classes[c],
      precision: Number(p.toFixed(4)),
      recall: Number(r.toFixed(4)),
      f1: Number(f1.toFixed(4)),
      support: supArr[c],
    });
  }
  const top1Acc = top1Correct / cTeY.length;
  const top5Acc = top5Correct / cTeY.length;
  const macroF1 = sumF1 / numClasses;
  const weightedF1 = sumWF1 / cTeY.length;
  log(
    'CLASSIFIER TEST (' + numClasses + ' classes, n=' + cTeY.length + ') | ' +
    'Top1=' + (top1Acc * 100).toFixed(2) + '% Top5=' + (top5Acc * 100).toFixed(2) + '% ' +
    'MacroF1=' + (macroF1 * 100).toFixed(2) + '% InDistAccept=' + ((testInDistAccepted / cTeY.length) * 100).toFixed(2) + '%'
  );

  // Measure Unknown-Variety OOD Rejection on real held-out Unknown rice
  const oodMeta = await (await fetch('/ood/meta.json')).json();
  let unknownRejected = 0;
  if (oodMeta.unknownRiceCount > 0) {
    const uBuf = await (await fetch('/ood/unknown_rice_x.bin')).arrayBuffer();
    const uArr = new Uint8Array(uBuf);
    const uEmbs = await extractEmbeddings(uArr, oodMeta.unknownRiceCount);
    for (let i = 0; i < uEmbs.length; i++) {
      let maxSim = -1;
      for (let c = 0; c < numClasses; c++) {
        const sim = dot(uEmbs[i], centroids[c]);
        if (sim > maxSim) maxSim = sim;
      }
      if (maxSim < oodCosineThreshold) unknownRejected++;
    }
    log('OOD Unknown Rice Rejection: ' + unknownRejected + '/' + uEmbs.length + ' (' + ((unknownRejected / uEmbs.length) * 100).toFixed(1) + '%)');
  }

  // Single-image WebGL inference latency (50 samples)
  const latCount = Math.min(50, cTeY.length);
  const latencies = [];
  for (let i = 0; i < latCount; i++) {
    const xArr = fillPlainBatch(cTeX, i, 1, stride);
    const t0 = performance.now();
    const out = tf.tidy(() => clsModel.predict(tf.tensor4d(xArr, [1, H, W, C])));
    out.dataSync();
    out.dispose();
    latencies.push(performance.now() - t0);
  }
  const meanLatMs = latencies.reduce((a, b) => a + b, 0) / latencies.length;

  clsModel.dispose();

  return {
    backend,
    tfjsVersion: tf.version.tfjs,
    inputShape: [H, W, C],
    numClasses,
    classes: clsMeta.classes,
    clsParamCount,
    bestClsEpoch,
    clsHistory,
    temperature,
    oodCosineThreshold,
    energyThreshold,
    centroids,
    detectorMetrics: {
      threshold: detThreshold,
      testSamples: dTeY.length,
      accuracy: Number(detAcc.toFixed(5)),
      falseAcceptanceRate: Number(detFar.toFixed(5)),
      falseRejectionRate: Number(detFrr.toFixed(5)),
    },
    classifierMetrics: {
      testSamples: cTeY.length,
      top1Accuracy: Number(top1Acc.toFixed(5)),
      top5Accuracy: Number(top5Acc.toFixed(5)),
      macroPrecision: Number((sumP / numClasses).toFixed(5)),
      macroRecall: Number((sumR / numClasses).toFixed(5)),
      macroF1: Number(macroF1.toFixed(5)),
      weightedF1: Number(weightedF1.toFixed(5)),
      inDistRetentionRate: Number((testInDistAccepted / cTeY.length).toFixed(5)),
      unknownRiceOodCount: oodMeta.unknownRiceCount,
      unknownRiceRejectionRate: oodMeta.unknownRiceCount > 0 ? Number((unknownRejected / oodMeta.unknownRiceCount).toFixed(5)) : null,
      meanLatencyMs: Number(meanLatMs.toFixed(2)),
      perClass,
    },
    detectorArtifact,
    classifierArtifact,
  };
};
</script>
</body>
</html>`;
}

async function main() {
  if (!fs.existsSync(path.join(PACKED_CLS_DIR, 'meta.json'))) {
    throw new Error('Consolidated packed datasets missing. Run consolidate_rice_universe.py first.');
  }

  fs.mkdirSync(DETECTOR_OUT_DIR, { recursive: true });
  fs.mkdirSync(CLASSIFIER_OUT_DIR, { recursive: true });
  fs.mkdirSync(PUBLIC_RESEARCH_DIR, { recursive: true });

  const html = buildTrainerHtml();
  const server = http.createServer((req, res) => {
    const reqUrl = (req.url || '/').split('?')[0];
    if (reqUrl === '/') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
      res.end(html);
      return;
    }
    if (reqUrl === '/tf.min.js') {
      res.writeHead(200, { 'Content-Type': 'application/javascript' });
      fs.createReadStream(TFJS_BUNDLE_PATH).pipe(res);
      return;
    }
    const routeMap = [
      ['/det/', PACKED_DET_DIR],
      ['/cls/', PACKED_CLS_DIR],
      ['/ood/', PACKED_OOD_DIR],
    ];
    for (const [prefix, dir] of routeMap) {
      if (reqUrl.startsWith(prefix)) {
        const fp = path.join(dir, path.basename(reqUrl));
        if (fs.existsSync(fp)) {
          res.writeHead(200, {
            'Content-Type': fp.endsWith('.json') ? 'application/json' : 'application/octet-stream',
          });
          fs.createReadStream(fp).pipe(res);
          return;
        }
      }
    }
    res.writeHead(404);
    res.end('Not found');
  });

  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}/`;
  console.log(`RiceLens Trainer listening on ${baseUrl}`);

  const browser = await chromium.launch({
    executablePath: findSystemChrome(),
    headless: true,
    args: ['--use-gl=angle', '--enable-webgl', '--ignore-gpu-blocklist', '--no-sandbox'],
  });

  try {
    const page = await browser.newPage();
    page.on('console', (msg) => {
      if (msg.type() === 'log' || msg.type() === 'error') console.log(msg.text());
    });
    await page.goto(baseUrl, { waitUntil: 'load' });
    const result = await page.evaluate(() => window.runAllTraining());

    // Save Stage 1 Detector
    const detBuf = Buffer.from(result.detectorArtifact.weightsBase64, 'base64');
    const detSha = crypto.createHash('sha256').update(detBuf).digest('hex');
    fs.writeFileSync(path.join(DETECTOR_OUT_DIR, 'model.json'), result.detectorArtifact.modelJson, 'utf-8');
    fs.writeFileSync(path.join(DETECTOR_OUT_DIR, 'group1-shard1of1.bin'), detBuf);

    // Save Stage 2 Classifier
    const clsBuf = Buffer.from(result.classifierArtifact.weightsBase64, 'base64');
    const clsSha = crypto.createHash('sha256').update(clsBuf).digest('hex');
    fs.writeFileSync(path.join(CLASSIFIER_OUT_DIR, 'model.json'), result.classifierArtifact.modelJson, 'utf-8');
    fs.writeFileSync(path.join(CLASSIFIER_OUT_DIR, 'group1-shard1of1.bin'), clsBuf);

    console.log(
      `Saved Detector (${(detBuf.length / 1e6).toFixed(2)} MB) & Classifier (${(clsBuf.length / 1e6).toFixed(2)} MB)`,
    );

    const manifest = JSON.parse(
      fs.readFileSync(path.join(ARTIFACTS_DIR, 'consolidated_manifest.json'), 'utf-8'),
    );

    const trainedAt = new Date().toISOString();
    const metadata = {
      modelVersion: MODEL_VERSION,
      architectureName: 'ricelens_two_stage_cnn_v2',
      displayName: `RiceLens Two-Stage Recognition (${result.numClasses} Varieties)`,
      framework: `TensorFlow.js ${result.tfjsVersion} (${result.backend})`,
      inputShape: result.inputShape,
      pixelNormalization: { mode: 'scale_0_1', divisor: 255 },
      colorSpace: 'RGB',
      detectorUrl: '/models/detector/model.json',
      classifierUrl: '/models/classifier/model.json',
      classes: result.classes,
      varieties: manifest.varieties,
      lastConvLayerName: 'last_conv',
      embeddingLayerName: 'embedding',
      parameterCount: result.clsParamCount,
      trainedAt,
      ricePresenceThreshold: result.detectorMetrics.threshold,
      oodCosineThreshold: result.oodCosineThreshold,
      ...(result.energyThreshold !== undefined ? { energyThreshold: result.energyThreshold } : {}),
      temperature: Number(result.temperature.toFixed(6)),
      confidenceThreshold: 0.45,
      marginThreshold: 0.12,
      entropyThreshold: 0.72,
      classCentroids: result.centroids,
      sha256Detector: detSha,
      sha256Classifier: clsSha,
      sourceScript: 'machine-learning/training/train_ricelens_models.mjs',
    };
    fs.writeFileSync(path.join(PUBLIC_MODELS_DIR, 'metadata.json'), JSON.stringify(metadata), 'utf-8');

    const evaluation = {
      generatedAt: trainedAt,
      modelVersion: MODEL_VERSION,
      totalSupportedVarieties: result.numClasses,
      detectorMetrics: result.detectorMetrics,
      classifierMetrics: result.classifierMetrics,
      trainingHistory: result.clsHistory,
      datasetSummary: {
        splitCounts: manifest.splitCounts,
        excludedRareVarieties: manifest.excludedRareVarieties,
        oodCounts: manifest.oodCounts,
      },
      reproducibility: {
        seed: SEED,
        runtime: `TF.js ${result.tfjsVersion} (${result.backend})`,
        detectorWeightsSha256: detSha,
        classifierWeightsSha256: clsSha,
      },
    };
    fs.writeFileSync(
      path.join(PUBLIC_RESEARCH_DIR, 'evaluation.json'),
      JSON.stringify(evaluation, null, 2),
      'utf-8',
    );
    console.log('Saved metadata.json and evaluation.json successfully.');
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error('TRAINING FAILED:', err);
  process.exit(1);
});
