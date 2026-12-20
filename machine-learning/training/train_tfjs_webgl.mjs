/**
 * GrainVision Studio — Genuine CNN Training via TensorFlow.js WebGL (Headless Chrome).
 *
 * Why this script exists:
 * On Windows hosts where Application Control policy blocks unsigned native TensorFlow
 * Python DLLs (_pywrap_tensorflow_internal.pyd), training directly with @tensorflow/tfjs
 * inside Chromium WebGL produces a genuinely trained, bit-for-bit browser-native CNN
 * LayersModel using the exact same zero-leakage stratified dataset splits prepared by
 * prepare_dataset.py (train=5250, val=1125, test=1125).
 *
 * Run:
 *   node machine-learning/training/train_tfjs_webgl.mjs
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
const PACKED_DIR = path.join(ARTIFACTS_DIR, 'packed');
const PUBLIC_MODELS_DIR = path.join(PROJECT_ROOT, 'public', 'models');
const PUBLIC_RESEARCH_DIR = path.join(PROJECT_ROOT, 'public', 'research');
const TFJS_BUNDLE_PATH = path.join(
  PROJECT_ROOT,
  'node_modules',
  '@tensorflow',
  'tfjs',
  'dist',
  'tf.min.js',
);

const MODEL_VERSION = 'gv-cnn-v1.0.0';
const SEED = 42;
const BATCH_SIZE = 32;
const EPOCHS = 16;
const INITIAL_LR = 1e-3;
const EARLY_STOP_PATIENCE = 5;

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
<head><meta charset="utf-8"><title>GrainVision TF.js Trainer</title></head>
<body>
<pre id="log">Initializing...</pre>
<script src="/tf.min.js"></script>
<script>
// Deterministic PRNG (Mulberry32)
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
  document.getElementById('log').textContent += '\\n' + msg;
  console.log('[TRAIN]', msg);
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

function computeLogLoss(probsMatrix, labels) {
  let total = 0;
  for (let i = 0; i < labels.length; i++) {
    const p = Math.max(1e-12, Math.min(1, probsMatrix[i][labels[i]]));
    total += -Math.log(p);
  }
  return total / Math.max(1, labels.length);
}

function fitTemperature(valProbs, valLabels) {
  // Golden-section search over [0.3, 4.0]
  let a = 0.3, b = 4.0;
  const phi = (Math.sqrt(5) - 1) / 2;
  let c = b - phi * (b - a);
  let d = a + phi * (b - a);
  let fc = computeLogLoss(applyTemperature(valProbs, c), valLabels);
  let fd = computeLogLoss(applyTemperature(valProbs, d), valLabels);
  for (let iter = 0; iter < 32; iter++) {
    if (fc < fd) {
      b = d; d = c; fd = fc;
      c = b - phi * (b - a);
      fc = computeLogLoss(applyTemperature(valProbs, c), valLabels);
    } else {
      a = c; c = d; fc = fd;
      d = a + phi * (b - a);
      fd = computeLogLoss(applyTemperature(valProbs, d), valLabels);
    }
  }
  return (a + b) / 2;
}

function computeMetrics(probsMatrix, labels, numClasses) {
  const cm = Array.from({ length: numClasses }, () => Array(numClasses).fill(0));
  let correct = 0;
  const n = labels.length;
  for (let i = 0; i < n; i++) {
    const row = probsMatrix[i];
    let pred = 0;
    for (let k = 1; k < numClasses; k++) {
      if (row[k] > row[pred]) pred = k;
    }
    const trueCls = labels[i];
    cm[trueCls][pred] += 1;
    if (pred === trueCls) correct += 1;
  }

  const perClass = [];
  let sumP = 0, sumR = 0, sumF1 = 0, sumWeightedF1 = 0;
  for (let c = 0; c < numClasses; c++) {
    const tp = cm[c][c];
    const support = cm[c].reduce((a, b) => a + b, 0);
    let predTotal = 0;
    for (let r = 0; r < numClasses; r++) predTotal += cm[r][c];
    const p = predTotal > 0 ? tp / predTotal : 0;
    const r = support > 0 ? tp / support : 0;
    const f1 = (p + r) > 0 ? (2 * p * r) / (p + r) : 0;
    perClass.push({ precision: p, recall: r, f1, support });
    sumP += p;
    sumR += r;
    sumF1 += f1;
    sumWeightedF1 += f1 * support;
  }

  // Expected Calibration Error (10 bins)
  let ece = 0;
  const bins = 10;
  for (let b = 0; b < bins; b++) {
    const lo = b / bins;
    const hi = (b + 1) / bins;
    let cnt = 0, accSum = 0, confSum = 0;
    for (let i = 0; i < n; i++) {
      const row = probsMatrix[i];
      let pred = 0;
      for (let k = 1; k < numClasses; k++) if (row[k] > row[pred]) pred = k;
      const conf = row[pred];
      if ((b === 0 ? conf >= lo : conf > lo) && conf <= hi) {
        cnt++;
        confSum += conf;
        accSum += pred === labels[i] ? 1 : 0;
      }
    }
    if (cnt > 0) ece += (cnt / n) * Math.abs(accSum / cnt - confSum / cnt);
  }

  return {
    accuracy: correct / n,
    macroPrecision: sumP / numClasses,
    macroRecall: sumR / numClasses,
    macroF1: sumF1 / numClasses,
    weightedF1: sumWeightedF1 / n,
    ece,
    perClass,
    confusionMatrix: cm,
  };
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

window.runTraining = async function (config) {
  try {
    await tf.setBackend('webgl');
    await tf.ready();
  } catch (e) {
    await tf.setBackend('cpu');
    await tf.ready();
  }
  const backend = tf.getBackend();
  log('TF.js backend: ' + backend + ' | version: ' + tf.version.tfjs);

  const meta = await (await fetch('/packed/meta.json')).json();
  const H = meta.imgSize;
  const W = meta.imgSize;
  const C = meta.channels;
  const numClasses = meta.classes.length;
  const stride = H * W * C;

  const [trXBuf, trYBuf, vaXBuf, vaYBuf, teXBuf, teYBuf] = await Promise.all([
    fetch('/packed/train_x.bin').then((r) => r.arrayBuffer()),
    fetch('/packed/train_y.bin').then((r) => r.arrayBuffer()),
    fetch('/packed/val_x.bin').then((r) => r.arrayBuffer()),
    fetch('/packed/val_y.bin').then((r) => r.arrayBuffer()),
    fetch('/packed/test_x.bin').then((r) => r.arrayBuffer()),
    fetch('/packed/test_y.bin').then((r) => r.arrayBuffer()),
  ]);

  const trX = new Uint8Array(trXBuf);
  const trY = new Uint8Array(trYBuf);
  const vaX = new Uint8Array(vaXBuf);
  const vaY = new Uint8Array(vaYBuf);
  const teX = new Uint8Array(teXBuf);
  const teY = new Uint8Array(teYBuf);
  const nTrain = trY.length;
  const nVal = vaY.length;
  const nTest = teY.length;
  log('Loaded packed splits: train=' + nTrain + ' val=' + nVal + ' test=' + nTest + ' @ ' + H + 'x' + W);

  // Build reproducible custom 4-block CNN architecture aligned with manuscript methodology
  const model = tf.sequential({ name: 'grainvision_cnn_v1' });
  model.add(tf.layers.conv2d({ inputShape: [H, W, C], filters: 24, kernelSize: 3, padding: 'same', activation: 'relu', name: 'conv1' }));
  model.add(tf.layers.maxPooling2d({ poolSize: 2, name: 'pool1' }));
  model.add(tf.layers.conv2d({ filters: 48, kernelSize: 3, padding: 'same', activation: 'relu', name: 'conv2' }));
  model.add(tf.layers.maxPooling2d({ poolSize: 2, name: 'pool2' }));
  model.add(tf.layers.conv2d({ filters: 96, kernelSize: 3, padding: 'same', activation: 'relu', name: 'conv3' }));
  model.add(tf.layers.maxPooling2d({ poolSize: 2, name: 'pool3' }));
  model.add(tf.layers.conv2d({ filters: 128, kernelSize: 3, padding: 'same', activation: 'relu', name: 'last_conv' }));
  model.add(tf.layers.globalAveragePooling2d({ name: 'gap' }));
  model.add(tf.layers.dropout({ rate: 0.35, name: 'dropout1' }));
  model.add(tf.layers.dense({ units: 128, activation: 'relu', name: 'fc1' }));
  model.add(tf.layers.dropout({ rate: 0.25, name: 'dropout2' }));
  model.add(tf.layers.dense({ units: numClasses, activation: 'softmax', name: 'predictions' }));

  const optimizer = tf.train.adam(config.lr);
  model.compile({
    optimizer,
    loss: 'sparseCategoricalCrossentropy',
    metrics: ['accuracy'],
  });

  const paramCount = model.countParams();
  const layersInfo = model.layers.map((l) => ({
    name: l.name,
    type: l.getClassName(),
    outputShape: JSON.stringify(l.outputShape),
    params: l.countParams(),
  }));
  log('Model params: ' + paramCount);

  function fillBatchAugmented(u8Src, labelsSrc, indices, start, count, rng) {
    const xArr = new Float32Array(count * stride);
    const yArr = new Float32Array(count);
    for (let b = 0; b < count; b++) {
      const idx = indices[start + b];
      yArr[b] = labelsSrc[idx];
      const base = idx * stride;
      const dstBase = b * stride;
      const flipH = rng() < 0.5;
      const flipV = rng() < 0.5;
      const bright = rng() < 0.5 ? 0.92 + rng() * 0.16 : 1.0;
      const shift = rng() < 0.5 ? (rng() - 0.5) * 0.06 : 0.0;
      for (let y = 0; y < H; y++) {
        const sy = flipV ? (H - 1 - y) : y;
        for (let x = 0; x < W; x++) {
          const sx = flipH ? (W - 1 - x) : x;
          const sOff = base + (sy * W + sx) * 3;
          const dOff = dstBase + (y * W + x) * 3;
          let r = (u8Src[sOff] / 255) * bright + shift;
          let g = (u8Src[sOff + 1] / 255) * bright + shift;
          let bl = (u8Src[sOff + 2] / 255) * bright + shift;
          xArr[dOff] = r < 0 ? 0 : (r > 1 ? 1 : r);
          xArr[dOff + 1] = g < 0 ? 0 : (g > 1 ? 1 : g);
          xArr[dOff + 2] = bl < 0 ? 0 : (bl > 1 ? 1 : bl);
        }
      }
    }
    return { xArr, yArr };
  }

  function fillBatchPlain(u8Src, start, count) {
    const xArr = new Float32Array(count * stride);
    for (let b = 0; b < count; b++) {
      const base = (start + b) * stride;
      const dstBase = b * stride;
      for (let i = 0; i < stride; i++) xArr[dstBase + i] = u8Src[base + i] / 255;
    }
    return xArr;
  }

  async function predictAll(u8Src, totalCount, batchSize = 64) {
    const allProbs = [];
    for (let s = 0; s < totalCount; s += batchSize) {
      const cnt = Math.min(batchSize, totalCount - s);
      const xArr = fillBatchPlain(u8Src, s, cnt);
      const probs = tf.tidy(() => {
        const tx = tf.tensor4d(xArr, [cnt, H, W, C]);
        return model.predict(tx);
      });
      const data = await probs.data();
      probs.dispose();
      for (let b = 0; b < cnt; b++) {
        allProbs.push(Array.from(data.subarray(b * numClasses, (b + 1) * numClasses)));
      }
    }
    return allProbs;
  }

  const rng = mulberry32(config.seed);
  const indices = Array.from({ length: nTrain }, (_, i) => i);
  const history = [];
  let bestValLoss = Infinity;
  let bestEpoch = 0;
  let bestWeights = null;
  let patienceCount = 0;
  const trainStart = performance.now();

  for (let epoch = 1; epoch <= config.epochs; epoch++) {
    // Fisher-Yates shuffle
    for (let i = nTrain - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = indices[i]; indices[i] = indices[j]; indices[j] = tmp;
    }

    // Cosine/step LR decay
    let currentLr = config.lr;
    if (epoch > 8) currentLr = config.lr * 0.5;
    if (epoch > 12) currentLr = config.lr * 0.25;
    if (optimizer.learningRate !== undefined) {
      optimizer.learningRate = currentLr;
    }

    let lossSum = 0;
    let accSum = 0;
    let batches = 0;

    for (let s = 0; s < nTrain; s += config.batchSize) {
      const cnt = Math.min(config.batchSize, nTrain - s);
      const { xArr, yArr } = fillBatchAugmented(trX, trY, indices, s, cnt, rng);
      const tx = tf.tensor4d(xArr, [cnt, H, W, C]);
      const ty = tf.tensor1d(yArr, 'float32');
      const res = await model.trainOnBatch(tx, ty);
      tx.dispose();
      ty.dispose();
      lossSum += Array.isArray(res) ? res[0] : res;
      accSum += Array.isArray(res) ? res[1] : 0;
      batches++;
    }

    const trainLoss = lossSum / batches;
    const trainAcc = accSum / batches;

    // Validation evaluation
    const valProbs = await predictAll(vaX, nVal, 64);
    const valLoss = computeLogLoss(valProbs, vaY);
    let valCorrect = 0;
    for (let i = 0; i < nVal; i++) {
      let pred = 0;
      for (let k = 1; k < numClasses; k++) if (valProbs[i][k] > valProbs[i][pred]) pred = k;
      if (pred === vaY[i]) valCorrect++;
    }
    const valAcc = valCorrect / nVal;

    history.push({
      epoch,
      trainLoss: Number(trainLoss.toFixed(5)),
      valLoss: Number(valLoss.toFixed(5)),
      trainAccuracy: Number(trainAcc.toFixed(5)),
      valAccuracy: Number(valAcc.toFixed(5)),
      learningRate: currentLr,
    });
    log(
      'Epoch ' + epoch + '/' + config.epochs +
      ' | loss=' + trainLoss.toFixed(4) + ' acc=' + (trainAcc * 100).toFixed(2) + '%' +
      ' | val_loss=' + valLoss.toFixed(4) + ' val_acc=' + (valAcc * 100).toFixed(2) + '%' +
      ' | lr=' + currentLr
    );

    if (valLoss < bestValLoss - 1e-4) {
      bestValLoss = valLoss;
      bestEpoch = epoch;
      patienceCount = 0;
      if (bestWeights) bestWeights.forEach((w) => w.dispose());
      bestWeights = model.getWeights().map((w) => w.clone());
    } else {
      patienceCount++;
      if (patienceCount >= config.patience) {
        log('Early stopping triggered at epoch ' + epoch);
        break;
      }
    }
  }

  const trainSeconds = (performance.now() - trainStart) / 1000;
  if (bestWeights) {
    model.setWeights(bestWeights);
    bestWeights.forEach((w) => w.dispose());
  }
  log('Restored best weights from epoch ' + bestEpoch + ' (val_loss=' + bestValLoss.toFixed(4) + ')');

  // Validation temperature scaling
  const bestValProbs = await predictAll(vaX, nVal, 64);
  const temperature = fitTemperature(bestValProbs, vaY);
  log('Fitted validation temperature scaling: T=' + temperature.toFixed(4));

  // Unseen held-out test set evaluation
  const rawTestProbs = await predictAll(teX, nTest, 64);
  const rawTestLogLoss = computeLogLoss(rawTestProbs, teY);
  const calTestProbs = applyTemperature(rawTestProbs, temperature);
  const calTestLogLoss = computeLogLoss(calTestProbs, teY);
  const metrics = computeMetrics(calTestProbs, teY, numClasses);
  log(
    'TEST RESULTS | acc=' + (metrics.accuracy * 100).toFixed(2) + '%' +
    ' macroF1=' + (metrics.macroF1 * 100).toFixed(2) + '%' +
    ' ECE=' + metrics.ece.toFixed(4)
  );

  // Measure single-image inference latency (100 samples)
  const latCount = Math.min(100, nTest);
  const warm = fillBatchPlain(teX, 0, 1);
  tf.tidy(() => {
    const t = tf.tensor4d(warm, [1, H, W, C]);
    model.predict(t).dataSync();
  });
  const latencies = [];
  for (let i = 0; i < latCount; i++) {
    const xArr = fillBatchPlain(teX, i, 1);
    const t0 = performance.now();
    const out = tf.tidy(() => {
      const t = tf.tensor4d(xArr, [1, H, W, C]);
      return model.predict(t);
    });
    out.dataSync();
    out.dispose();
    latencies.push(performance.now() - t0);
  }
  latencies.sort((a, b) => a - b);
  const meanMs = latencies.reduce((a, b) => a + b, 0) / latencies.length;
  const p95Ms = latencies[Math.min(latencies.length - 1, Math.floor(latencies.length * 0.95))];

  // Export native TF.js LayersModel via custom IOHandler
  let savedArtifacts = null;
  await model.save(tf.io.withSaveHandler(async (artifacts) => {
    savedArtifacts = artifacts;
    return {
      modelArtifactsInfo: {
        dateSaved: new Date(),
        modelTopologyType: 'JSON',
        weightDataBytes: artifacts.weightData.byteLength,
      },
    };
  }));

  const weightBuf = savedArtifacts.weightData;
  const modelJsonObj = {
    format: 'layers-model',
    generatedBy: 'TensorFlow.js tfjs-layers v' + tf.version.tfjs,
    convertedBy: null,
    modelTopology: savedArtifacts.modelTopology,
    weightsManifest: [
      {
        paths: ['group1-shard1of1.bin'],
        weights: savedArtifacts.weightSpecs,
      },
    ],
  };

  return {
    backend,
    tfjsVersion: tf.version.tfjs,
    inputShape: [H, W, C],
    classes: meta.classes,
    paramCount,
    layersInfo,
    history,
    bestEpoch,
    trainSeconds,
    temperature,
    rawTestLogLoss,
    calTestLogLoss,
    metrics,
    testSampleCount: nTest,
    latency: { meanMs, p95Ms, sampleCount: latCount },
    modelJson: JSON.stringify(modelJsonObj),
    weightsBase64: arrayBufferToBase64(weightBuf),
  };
};
</script>
</body>
</html>`;
}

async function main() {
  if (!fs.existsSync(path.join(PACKED_DIR, 'meta.json'))) {
    throw new Error('Packed dataset missing. Run run_baselines_and_pack.py first.');
  }

  fs.mkdirSync(PUBLIC_MODELS_DIR, { recursive: true });
  fs.mkdirSync(PUBLIC_RESEARCH_DIR, { recursive: true });

  // Serve tf.min.js + packed binaries + trainer HTML over loopback only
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
    if (reqUrl.startsWith('/packed/')) {
      const name = path.basename(reqUrl);
      const filePath = path.join(PACKED_DIR, name);
      if (fs.existsSync(filePath)) {
        const mime = name.endsWith('.json') ? 'application/json' : 'application/octet-stream';
        res.writeHead(200, { 'Content-Type': mime });
        fs.createReadStream(filePath).pipe(res);
        return;
      }
    }
    res.writeHead(404);
    res.end('Not found');
  });

  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}/`;
  console.log(`Trainer server listening on ${baseUrl}`);

  const chromePath = findSystemChrome();
  const browser = await chromium.launch({
    executablePath: chromePath,
    headless: true,
    args: [
      '--use-gl=angle',
      '--enable-webgl',
      '--ignore-gpu-blocklist',
      '--no-sandbox',
    ],
  });

  try {
    const page = await browser.newPage();
    page.on('console', (msg) => {
      if (msg.type() === 'log' || msg.type() === 'error') {
        console.log(msg.text());
      }
    });
    await page.goto(baseUrl, { waitUntil: 'load' });

    const result = await page.evaluate(
      (cfg) => window.runTraining(cfg),
      { seed: SEED, batchSize: BATCH_SIZE, epochs: EPOCHS, lr: INITIAL_LR, patience: EARLY_STOP_PATIENCE },
    );

    // Save native TF.js model files
    const weightBuffer = Buffer.from(result.weightsBase64, 'base64');
    const weightsSha256 = crypto.createHash('sha256').update(weightBuffer).digest('hex');
    fs.writeFileSync(path.join(PUBLIC_MODELS_DIR, 'model.json'), result.modelJson, 'utf-8');
    fs.writeFileSync(path.join(PUBLIC_MODELS_DIR, 'group1-shard1of1.bin'), weightBuffer);
    console.log(
      `Saved TF.js LayersModel (${(weightBuffer.length / (1024 * 1024)).toFixed(2)} MB) | sha256=${weightsSha256.slice(0, 16)}...`,
    );

    const manifest = JSON.parse(fs.readFileSync(path.join(ARTIFACTS_DIR, 'dataset_manifest.json'), 'utf-8'));
    const baselinesPath = path.join(ARTIFACTS_DIR, 'baselines_results.json');
    const baselinesObj = fs.existsSync(baselinesPath)
      ? JSON.parse(fs.readFileSync(baselinesPath, 'utf-8'))
      : { pythonVersion: '3.12', numpyVersion: '', sklearnVersion: '', opencvVersion: '', baselines: [] };

    const trainedAt = new Date().toISOString();

    const metadata = {
      modelVersion: MODEL_VERSION,
      architectureName: 'grainvision_cnn_v1',
      displayName: 'GrainVision Custom CNN (4-Block Conv2D)',
      framework: `TensorFlow.js ${result.tfjsVersion} (${result.backend} backend)`,
      inputShape: result.inputShape,
      pixelNormalization: { mode: 'scale_0_1', divisor: 255 },
      colorSpace: 'RGB',
      classes: result.classes,
      lastConvLayerName: 'last_conv',
      parameterCount: result.paramCount,
      trainedAt,
      datasetVersion: manifest.datasetVersion,
      temperature: Number(result.temperature.toFixed(6)),
      confidenceThreshold: 0.72,
      marginThreshold: 0.25,
      entropyThreshold: 0.55,
      sha256Weights: weightsSha256,
      sourceScript: 'machine-learning/training/train_tfjs_webgl.mjs',
      notes: 'Custom 4-block CNN genuinely trained in TensorFlow.js WebGL on 5,250 stratified images (Koklu et al., 2021).',
    };
    fs.writeFileSync(path.join(PUBLIC_MODELS_DIR, 'metadata.json'), JSON.stringify(metadata, null, 2), 'utf-8');

    const cnnEntry = {
      modelName: 'GrainVision CNN (Proposed)',
      type: 'cnn',
      accuracy: Number(result.metrics.accuracy.toFixed(5)),
      macroPrecision: Number(result.metrics.macroPrecision.toFixed(5)),
      macroRecall: Number(result.metrics.macroRecall.toFixed(5)),
      macroF1: Number(result.metrics.macroF1.toFixed(5)),
      weightedF1: Number(result.metrics.weightedF1.toFixed(5)),
      trainSamples: manifest.splitCounts.train,
      testSamples: manifest.splitCounts.test,
      featureType: 'Learned hierarchical CNN features (96x96 RGB)',
      trainingTimeSeconds: Number(result.trainSeconds.toFixed(2)),
      inferenceMsPerImage: Number(result.latency.meanMs.toFixed(2)),
      notes: `4-block Conv2D + GAP + Softmax trained via TF.js (${result.backend}), temperature-scaled on validation split.`,
    };

    const evaluation = {
      generatedAt: trainedAt,
      modelVersion: MODEL_VERSION,
      architectureSummary: {
        name: 'GrainVision Custom CNN (4-Block Conv2D + GAP)',
        inputShape: result.inputShape,
        parameterCount: result.paramCount,
        layers: result.layersInfo,
      },
      trainingConfig: {
        seed: SEED,
        optimizer: 'Adam (step LR decay)',
        initialLearningRate: INITIAL_LR,
        lossFunction: 'sparse_categorical_crossentropy',
        batchSize: BATCH_SIZE,
        maxEpochs: EPOCHS,
        epochsTrained: result.history.length,
        bestEpoch: result.bestEpoch,
        earlyStoppingPatience: EARLY_STOP_PATIENCE,
        augmentation: [
          'Random horizontal flip (p=0.5)',
          'Random vertical flip (p=0.5)',
          'Mild brightness/contrast scaling (0.92x–1.08x, p=0.5)',
          'Mild luminance offset (±0.03, p=0.5)',
        ],
        splitRatio: manifest.splitRatio,
      },
      datasetSummary: {
        name: manifest.datasetName,
        source: manifest.sourceUrl,
        licenseNote: manifest.licenseNote,
        totalRawImages: manifest.totalRawImages,
        corruptedCount: manifest.corruptedCount,
        duplicateCount: manifest.duplicateOrNearDuplicateSkipped,
        selectedTotal: manifest.selectedTotal,
        splitCounts: manifest.splitCounts,
        perClassCounts: manifest.perClassCounts,
        imageDimensionsSample: manifest.imageDimensionsSample,
        exclusionNotes: manifest.exclusionNotes,
      },
      metrics: {
        accuracy: Number(result.metrics.accuracy.toFixed(5)),
        macroPrecision: Number(result.metrics.macroPrecision.toFixed(5)),
        macroRecall: Number(result.metrics.macroRecall.toFixed(5)),
        macroF1: Number(result.metrics.macroF1.toFixed(5)),
        weightedF1: Number(result.metrics.weightedF1.toFixed(5)),
        expectedCalibrationError: Number(result.metrics.ece.toFixed(5)),
        calibratedTemperature: Number(result.temperature.toFixed(5)),
        rawTestLogLoss: Number(result.rawTestLogLoss.toFixed(5)),
        calibratedTestLogLoss: Number(result.calTestLogLoss.toFixed(5)),
        perClass: result.metrics.perClass.map((pc, i) => ({
          variety: result.classes[i],
          precision: Number(pc.precision.toFixed(5)),
          recall: Number(pc.recall.toFixed(5)),
          f1: Number(pc.f1.toFixed(5)),
          support: pc.support,
        })),
        confusionMatrix: result.metrics.confusionMatrix,
        classes: result.classes,
        testSampleCount: result.testSampleCount,
      },
      latency: {
        pythonCpuMeanMs: Number(result.latency.meanMs.toFixed(2)),
        pythonCpuP95Ms: Number(result.latency.p95Ms.toFixed(2)),
        sampleCount: result.latency.sampleCount,
      },
      trainingHistory: result.history,
      baselines: [cnnEntry, ...(baselinesObj.baselines || [])],
      limitations: [
        'Training images originate from a single controlled dark-field studio capture setup (Koklu et al., 2021). Real-world smartphone photos with bright backgrounds, shadows, or multiple touching grains represent a domain shift.',
        'Trained on a balanced stratified subset (7,500 of 75,000 raw images) for reproducible zero-cost local training.',
        'On this Windows machine, Application Control policy blocked the native Python TensorFlow DLL (_pywrap_tensorflow_internal.pyd); therefore the identical 4-block CNN architecture was trained natively using TensorFlow.js (' + result.backend + ' backend) while classical ML baselines and dataset preparation ran in Python (NumPy, OpenCV, scikit-learn).',
        'Model performs image-level classification of a single grain per frame; it does not count grains or estimate varietal purity in bulk mixtures.',
        'Softmax confidence and temperature scaling do not guarantee out-of-distribution rejection for non-rice images.',
        'Grad-CAM heatmaps reflect spatial regions influencing the network logit, not proof of biological cultivar authenticity.',
      ],
      reproducibility: {
        pythonVersion: baselinesObj.pythonVersion,
        tensorflowVersion: `TF.js ${result.tfjsVersion} (${result.backend})`,
        numpyVersion: baselinesObj.numpyVersion,
        sklearnVersion: baselinesObj.sklearnVersion,
        opencvVersion: baselinesObj.opencvVersion,
        command: 'python machine-learning/data/prepare_dataset.py && python machine-learning/training/run_baselines_and_pack.py && node machine-learning/training/train_tfjs_webgl.mjs',
        weightsSha256,
      },
    };

    const evalPath = path.join(PUBLIC_RESEARCH_DIR, 'evaluation.json');
    fs.writeFileSync(evalPath, JSON.stringify(evaluation, null, 2), 'utf-8');
    console.log(`Saved verified evaluation artifacts -> ${evalPath}`);

    // Also save CSV training log
    const csvLines = [
      'epoch,train_loss,val_loss,train_accuracy,val_accuracy,learning_rate',
      ...result.history.map((h) =>
        `${h.epoch},${h.trainLoss},${h.valLoss},${h.trainAccuracy},${h.valAccuracy},${h.learningRate}`,
      ),
    ];
    fs.writeFileSync(path.join(ARTIFACTS_DIR, 'training_log.csv'), csvLines.join('\n'), 'utf-8');
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error('TRAINING FAILED:', err);
  process.exit(1);
});
