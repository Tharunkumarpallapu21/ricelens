import type { ImageQualityReport } from '@/types/grainvision';
import {
  MAX_IMAGE_DIMENSION_PX,
  MIN_IMAGE_DIMENSION_PX,
} from '@/utils/security';

export interface DecodedImage {
  element: HTMLImageElement;
  width: number;
  height: number;
  dispose: () => void;
}

export function loadImageElement(file: File): Promise<DecodedImage> {
  return new Promise((resolve, reject) => {
    const objectUrl = URL.createObjectURL(file);
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => {
      const width = img.naturalWidth;
      const height = img.naturalHeight;
      if (!width || !height) {
        URL.revokeObjectURL(objectUrl);
        reject(new Error('Image decoded with zero dimensions.'));
        return;
      }
      if (width > MAX_IMAGE_DIMENSION_PX || height > MAX_IMAGE_DIMENSION_PX) {
        URL.revokeObjectURL(objectUrl);
        reject(
          new Error(
            `Image dimensions (${width}×${height}) exceed the safe decoding limit (${MAX_IMAGE_DIMENSION_PX}px).`,
          ),
        );
        return;
      }
      resolve({
        element: img,
        width,
        height,
        dispose: () => URL.revokeObjectURL(objectUrl),
      });
    };
    img.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      reject(new Error('Failed to decode image. The file may be corrupted or truncated.'));
    };
    img.src = objectUrl;
  });
}

export function loadImageFromUrl(src: string): Promise<DecodedImage> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.decoding = 'async';
    img.onload = () => {
      resolve({
        element: img,
        width: img.naturalWidth,
        height: img.naturalHeight,
        dispose: () => {
          // URL owned by caller
        },
      });
    };
    img.onerror = () => reject(new Error(`Could not load reference image: ${src}`));
    img.src = src;
  });
}

/**
 * Analyze decoded image quality using a bounded analysis canvas.
 * Screens for empty/blank frames, severe blur, exposure extremes, low resolution,
 * and unusual aspect ratios without fabricating guarantees about OOD rejection.
 */
export function analyzeImageQuality(
  img: HTMLImageElement,
  fileMeta: { size: number; type: string },
): ImageQualityReport {
  const width = img.naturalWidth;
  const height = img.naturalHeight;
  const aspectRatio = width / Math.max(1, height);

  const sampleSize = 128;
  const canvas = document.createElement('canvas');
  canvas.width = sampleSize;
  canvas.height = sampleSize;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });

  if (!ctx) {
    return {
      width,
      height,
      fileSizeBytes: fileMeta.size,
      mimeType: fileMeta.type || 'image/unknown',
      aspectRatio,
      meanLuminance: 0,
      stdLuminance: 0,
      blurVariance: 0,
      darkPixelRatio: 0,
      brightPixelRatio: 0,
      foregroundRatio: 0,
      isBlank: false,
      isBlurry: false,
      isUnderexposed: false,
      isOverexposed: false,
      isLowResolution: width < 96 || height < 96,
      isExtremeAspect: aspectRatio > 2.2 || aspectRatio < 1 / 2.2,
      suitabilityStatus: 'caution',
      warnings: ['Canvas 2D context unavailable; image quality heuristics were skipped.'],
    };
  }

  ctx.drawImage(img, 0, 0, sampleSize, sampleSize);
  const { data } = ctx.getImageData(0, 0, sampleSize, sampleSize);
  const totalPixels = sampleSize * sampleSize;
  const gray = new Float32Array(totalPixels);

  let sum = 0;
  let darkCount = 0;
  let brightCount = 0;

  for (let i = 0; i < totalPixels; i++) {
    const r = data[i * 4];
    const g = data[i * 4 + 1];
    const b = data[i * 4 + 2];
    const luma = 0.299 * r + 0.587 * g + 0.114 * b;
    gray[i] = luma;
    sum += luma;
    if (luma < 12) darkCount++;
    if (luma > 243) brightCount++;
  }

  const meanLuminance = sum / totalPixels;
  let varSum = 0;
  for (let i = 0; i < totalPixels; i++) {
    const d = gray[i] - meanLuminance;
    varSum += d * d;
  }
  const stdLuminance = Math.sqrt(varSum / totalPixels);

  // Foreground ratio relative to border background median/mean
  let borderSum = 0;
  let borderCount = 0;
  for (let x = 0; x < sampleSize; x++) {
    borderSum += gray[x];
    borderSum += gray[(sampleSize - 1) * sampleSize + x];
    borderCount += 2;
  }
  for (let y = 1; y < sampleSize - 1; y++) {
    borderSum += gray[y * sampleSize];
    borderSum += gray[y * sampleSize + (sampleSize - 1)];
    borderCount += 2;
  }
  const borderMean = borderSum / Math.max(1, borderCount);
  let fgCount = 0;
  for (let i = 0; i < totalPixels; i++) {
    if (Math.abs(gray[i] - borderMean) > 26) fgCount++;
  }
  const foregroundRatio = fgCount / totalPixels;

  // Discrete Laplacian variance as focus/sharpness estimator
  let lapSum = 0;
  let lapSqSum = 0;
  let lapCount = 0;
  for (let y = 1; y < sampleSize - 1; y++) {
    for (let x = 1; x < sampleSize - 1; x++) {
      const idx = y * sampleSize + x;
      const lap =
        gray[idx - sampleSize] +
        gray[idx + sampleSize] +
        gray[idx - 1] +
        gray[idx + 1] -
        4 * gray[idx];
      lapSum += lap;
      lapSqSum += lap * lap;
      lapCount++;
    }
  }
  const lapMean = lapSum / Math.max(1, lapCount);
  const blurVariance = lapSqSum / Math.max(1, lapCount) - lapMean * lapMean;

  const darkPixelRatio = darkCount / totalPixels;
  const brightPixelRatio = brightCount / totalPixels;

  const isBlank = stdLuminance < 4.5;
  const isLowResolution = width < 96 || height < 96;
  const isBelowMinimum = width < MIN_IMAGE_DIMENSION_PX || height < MIN_IMAGE_DIMENSION_PX;
  const isBlurry = !isBlank && blurVariance < 55;
  const isUnderexposed = !isBlank && meanLuminance < 6 && darkPixelRatio > 0.985;
  const isOverexposed = !isBlank && meanLuminance > 225 && brightPixelRatio > 0.72;
  const isExtremeAspect = aspectRatio > 2.2 || aspectRatio < 1 / 2.2;

  const warnings: string[] = [];
  if (isBelowMinimum) {
    warnings.push(
      `Image dimensions (${width}×${height}px) are below the ${MIN_IMAGE_DIMENSION_PX}px minimum required for inspection.`,
    );
  } else if (isLowResolution) {
    warnings.push(
      `Low spatial resolution (${width}×${height}px). Upscaling to the model input size may discard grain texture cues.`,
    );
  }
  if (isBlank) {
    warnings.push(
      'Image appears nearly uniform or blank (very low luminance variance). No distinguishable grain structure detected.',
    );
  }
  if (isUnderexposed) {
    warnings.push(
      'Severe underexposure detected: almost the entire frame is dark. Verify lighting and grain visibility.',
    );
  }
  if (isOverexposed) {
    warnings.push(
      'Severe overexposure detected: excessive saturated white pixels may obscure surface texture and edges.',
    );
  }
  if (isBlurry) {
    warnings.push(
      `Low sharpness estimate (Laplacian variance ${blurVariance.toFixed(1)}). Defocus or motion blur can reduce reliability.`,
    );
  }
  if (isExtremeAspect) {
    warnings.push(
      `Unusual aspect ratio (${aspectRatio.toFixed(2)}:1). Resizing to a square CNN input will distort grain geometry.`,
    );
  }
  if (!isBlank && borderMean > 130) {
    warnings.push(
      'Bright background detected. The training dataset consists of single grains photographed on a uniform dark background; light or cluttered backgrounds can degrade reliability.',
    );
  }
  if (!isBlank && foregroundRatio > 0.65) {
    warnings.push(
      'High non-background pixel coverage detected. This model evaluates single-grain overhead images rather than dense piles or unrelated scenes.',
    );
  }

  let suitabilityStatus: ImageQualityReport['suitabilityStatus'] = 'suitable';
  if (isBelowMinimum || isBlank || isUnderexposed || (isOverexposed && isBlurry)) {
    suitabilityStatus = 'unsuitable';
  } else if (warnings.length > 0) {
    suitabilityStatus = 'caution';
  }

  return {
    width,
    height,
    fileSizeBytes: fileMeta.size,
    mimeType: fileMeta.type || 'image/unknown',
    aspectRatio,
    meanLuminance,
    stdLuminance,
    blurVariance,
    darkPixelRatio,
    brightPixelRatio,
    foregroundRatio,
    isBlank,
    isBlurry,
    isUnderexposed,
    isOverexposed,
    isLowResolution,
    isExtremeAspect,
    suitabilityStatus,
    warnings,
  };
}

export function createThumbnailDataUrl(img: HTMLImageElement, maxSide = 160): string {
  const ratio = Math.min(1, maxSide / Math.max(img.naturalWidth, img.naturalHeight));
  const w = Math.max(1, Math.round(img.naturalWidth * ratio));
  const h = Math.max(1, Math.round(img.naturalHeight * ratio));
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';
  ctx.drawImage(img, 0, 0, w, h);
  return canvas.toDataURL('image/jpeg', 0.8);
}

export function createPreprocessedPreview(
  img: HTMLImageElement,
  targetSize: number,
): string {
  const canvas = document.createElement('canvas');
  canvas.width = targetSize;
  canvas.height = targetSize;
  const ctx = canvas.getContext('2d');
  if (!ctx) return '';
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, 0, 0, targetSize, targetSize);
  return canvas.toDataURL('image/png');
}
