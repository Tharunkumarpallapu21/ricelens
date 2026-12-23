/**
 * Verify numerical parity between exported TF.js LayersModel and Keras reference outputs.
 * Uses the repository's installed `@tensorflow/tfjs` package (CPU backend in Node.js).
 *
 * Usage:
 *   node machine-learning/v3/verify_tfjs_parity.mjs <exported_model_dir> [--tol 1e-4]
 */
import fs from 'node:fs';
import path from 'node:path';
import * as tf from '@tensorflow/tfjs';

function parseArgs(argv) {
  const dir = argv[2];
  if (!dir) {
    throw new Error('Usage: node verify_tfjs_parity.mjs <exported_model_dir> [--tol 1e-4]');
  }
  let tol = 1e-4;
  const tolIdx = argv.indexOf('--tol');
  if (tolIdx !== -1 && argv[tolIdx + 1]) {
    tol = Number(argv[tolIdx + 1]);
  }
  return { dir: path.resolve(dir), tol };
}

function readFloat32(filePath) {
  const buf = fs.readFileSync(filePath);
  return new Float32Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
}

function makeFileIOHandler(modelDir) {
  const modelJson = JSON.parse(fs.readFileSync(path.join(modelDir, 'model.json'), 'utf8'));
  const manifest = modelJson.weightsManifest[0];
  const weightChunks = manifest.paths.map((p) => fs.readFileSync(path.join(modelDir, p)));
  const totalBytes = weightChunks.reduce((acc, c) => acc + c.byteLength, 0);
  const weightBuf = Buffer.concat(weightChunks, totalBytes);
  const weightData = weightBuf.buffer.slice(weightBuf.byteOffset, weightBuf.byteOffset + weightBuf.byteLength);

  return {
    async load() {
      return {
        modelTopology: modelJson.modelTopology,
        weightSpecs: manifest.weights,
        weightData,
        format: modelJson.format,
        generatedBy: modelJson.generatedBy,
        convertedBy: modelJson.convertedBy,
      };
    },
  };
}

async function main() {
  const { dir, tol } = parseArgs(process.argv);
  const meta = JSON.parse(fs.readFileSync(path.join(dir, 'parity_meta.json'), 'utf8'));
  const inputData = readFloat32(path.join(dir, 'parity_input.f32'));
  const expectedData = readFloat32(path.join(dir, 'parity_expected.f32'));

  await tf.ready();
  const model = await tf.loadLayersModel(makeFileIOHandler(dir));
  const inputTensor = tf.tensor(inputData, meta.input_shape, 'float32');

  const t0 = performance.now();
  const predTensor = model.predict(inputTensor);
  const actualData = await predTensor.data();
  const inferMs = performance.now() - t0;

  if (actualData.length !== expectedData.length) {
    throw new Error(`Output length mismatch: got ${actualData.length}, expected ${expectedData.length}`);
  }

  let maxAbsDiff = 0;
  let sumAbsDiff = 0;
  let nanCount = 0;
  for (let i = 0; i < actualData.length; i++) {
    const a = actualData[i];
    const e = expectedData[i];
    if (!Number.isFinite(a)) {
      nanCount++;
      continue;
    }
    const d = Math.abs(a - e);
    if (d > maxAbsDiff) maxAbsDiff = d;
    sumAbsDiff += d;
  }
  const meanAbsDiff = sumAbsDiff / actualData.length;

  const passed = nanCount === 0 && maxAbsDiff <= tol;
  const result = {
    modelDir: dir,
    backend: tf.getBackend(),
    inputShape: meta.input_shape,
    outputShape: predTensor.shape,
    batchInferenceMs: Number(inferMs.toFixed(2)),
    meanAbsDiff,
    maxAbsDiff,
    nanCount,
    tolerance: tol,
    passed,
  };
  console.log(JSON.stringify(result, null, 2));

  inputTensor.dispose();
  predTensor.dispose();
  model.dispose();

  if (!passed) {
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
