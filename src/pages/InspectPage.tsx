import { useCallback, useEffect, useRef, useState } from 'react';
import { Link, useLocation, useSearchParams } from 'react-router-dom';
import { AnimatePresence, motion } from 'motion/react';
import {
  AlertTriangle,
  BookmarkCheck,
  Camera,
  Download,
  Loader2,
  RotateCcw,
  Upload,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { modelService, type LoadProgress } from '@/inference/modelService';
import { saveHistoryRecord } from '@/storage/historyDb';
import { loadImageElement, loadImageFromUrl, createThumbnailDataUrl } from '@/utils/imageQuality';
import { exportInferenceJson } from '@/utils/exporters';
import { loadSupportedVarieties } from '@/utils/varieties';
import type { DynamicVarietyItem } from '@/types/grainvision';
import { formatMs, formatPercent } from '@/utils/format';
import { MOTION_EASE } from '@/utils/motion';
import { safeRevokeObjectUrl, validateImageFile } from '@/utils/security';
import { MaskedHeadline } from '@/components/EditorialReveal';
import { Top5ConfidenceChart } from '@/components/Top5ConfidenceChart';
import {
  HELD_OUT_SAMPLES,
  SampleGalleryStrip,
  type HeldOutSample,
} from '@/components/SampleGalleryStrip';
import type { InferenceResult } from '@/types/grainvision';

type ViewMode = 'original' | 'preprocessed' | 'gradcam';

export function InspectPage() {
  const location = useLocation();
  const [searchParams] = useSearchParams();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const cameraInputRef = useRef<HTMLInputElement | null>(null);
  const currentImgElRef = useRef<HTMLImageElement | null>(null);
  const handledStateRef = useRef<File | null>(null);
  const loadedSampleRef = useRef<string | null>(null);

  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [fileName, setFileName] = useState('');
  const [fileError, setFileError] = useState<string | null>(null);
  const [modelError, setModelError] = useState<string | null>(null);
  const [modelProgress, setModelProgress] = useState<LoadProgress | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isRunning, setIsRunning] = useState(false);
  const [result, setResult] = useState<InferenceResult | null>(null);
  const [savedId, setSavedId] = useState<string | null>(null);
  const [sourceType, setSourceType] = useState<'single' | 'camera'>('single');
  const [varietiesMap, setVarietiesMap] = useState<Record<string, DynamicVarietyItem>>({});

  useEffect(() => {
    void loadSupportedVarieties()
      .then((list) => {
        const map: Record<string, DynamicVarietyItem> = {};
        for (const item of list) map[item.name] = item;
        setVarietiesMap(map);
      })
      .catch(() => {});
  }, []);
  const [announcement, setAnnouncement] = useState('');

  const [viewMode, setViewMode] = useState<ViewMode>('original');
  const [heatmapOpacity, setHeatmapOpacity] = useState(0.62);
  const [zoom, setZoom] = useState(1);

  useEffect(() => {
    return () => {
      safeRevokeObjectUrl(imageUrl);
    };
  }, [imageUrl]);

  const runInference = useCallback(
    async (img: HTMLImageElement, meta: { name: string; size: number; type: string }) => {
      setIsRunning(true);
      setModelError(null);
      setSavedId(null);
      setAnnouncement('Analyzing photograph…');
      try {
        await modelService.ensureLoaded((p) => setModelProgress(p));
        const res = await modelService.classifyImage(img, meta, { computeGradCam: true });
        setResult(res);
        setModelProgress(null);
        setAnnouncement(
          res.predictedVariety
            ? `Predicted ${res.predictedVariety} at ${(res.confidence * 100).toFixed(1)} percent confidence.`
            : `Result: ${res.outcome.replace(/_/g, ' ')}`,
        );
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Classification failed.';
        setModelError(msg);
        setAnnouncement(msg);
      } finally {
        setIsRunning(false);
      }
    },
    [],
  );

  const handleFile = useCallback(
    async (file: File) => {
      setFileError(null);
      setResult(null);
      setViewMode('original');
      setZoom(1);

      const validation = await validateImageFile(file);
      if (!validation.valid) {
        setFileError(validation.error ?? 'Unsupported image file.');
        return;
      }

      try {
        const decoded = await loadImageElement(file);
        safeRevokeObjectUrl(imageUrl);
        const displayUrl = URL.createObjectURL(file);
        currentImgElRef.current = decoded.element;
        setImageUrl(displayUrl);
        setFileName(file.name);
        decoded.dispose();
        await runInference(decoded.element, {
          name: file.name,
          size: file.size,
          type: file.type,
        });
      } catch (err) {
        setFileError(err instanceof Error ? err.message : 'Unable to decode image.');
      }
    },
    [imageUrl, runInference],
  );

  const handleSelectSample = useCallback(
    async (sample: HeldOutSample) => {
      setFileError(null);
      setResult(null);
      setViewMode('original');
      setZoom(1);
      try {
        const resp = await fetch(sample.url);
        if (!resp.ok) throw new Error('Sample unavailable.');
        const blob = await resp.blob();
        const decoded = await loadImageFromUrl(sample.url);
        safeRevokeObjectUrl(imageUrl);
        currentImgElRef.current = decoded.element;
        setImageUrl(sample.url);
        setFileName(sample.fileName);
        await runInference(decoded.element, {
          name: sample.fileName,
          size: blob.size,
          type: blob.type || 'image/jpeg',
        });
      } catch (err) {
        setFileError(err instanceof Error ? err.message : 'Failed to load sample.');
      }
    },
    [imageUrl, runInference],
  );

  useEffect(() => {
    const state = location.state as { capturedFile?: File } | null;
    if (state?.capturedFile && handledStateRef.current !== state.capturedFile) {
      handledStateRef.current = state.capturedFile;
      setSourceType('camera');
      void handleFile(state.capturedFile);
    }
  }, [location.state, handleFile]);

  useEffect(() => {
    const sampleId = searchParams.get('sample');
    if (!sampleId || loadedSampleRef.current === sampleId) return;
    const found = HELD_OUT_SAMPLES.find((s) => s.id === sampleId);
    if (found) {
      loadedSampleRef.current = sampleId;
      void handleSelectSample(found);
    }
  }, [searchParams, handleSelectSample]);

  const handleSave = async () => {
    if (!result || result.outcome !== 'identified' || !currentImgElRef.current || !result.predictedVariety) return;
    const thumb = createThumbnailDataUrl(currentImgElRef.current, 160);
    await saveHistoryRecord({
      id: result.id,
      fileName: result.fileName,
      thumbnailDataUrl: thumb,
      predictedVariety: result.predictedVariety,
      outcome: result.outcome,
      ricePresenceScore: result.ricePresenceScore,
      scores: result.scores.slice(0, 5),
      confidence: result.confidence,
      uncertaintyReasons: result.uncertainty.reasons,
      qualityStatus: result.quality.suitabilityStatus,
      qualityWarnings: result.quality.warnings,
      timestamp: result.timestamp,
      modelVersion: result.modelVersion,
      processingDurationMs: result.processingDurationMs,
      reviewStatus: result.uncertainty.requiresReview ? 'review_required' : 'auto_accepted',
      source: sourceType,
    });
    setSavedId(result.id);
  };

  const handleIdentifyAnother = () => {
    safeRevokeObjectUrl(imageUrl);
    setSourceType('single');
    setImageUrl(null);
    setFileName('');
    setFileError(null);
    setModelError(null);
    setResult(null);
    setSavedId(null);
    setViewMode('original');
    setZoom(1);
    currentImgElRef.current = null;
  };

  const outcomeTitle = !result
    ? ''
    : result.outcome === 'no_rice_detected'
      ? 'No rice detected'
      : result.outcome === 'unsuitable_image'
        ? 'Unsuitable image'
        : result.outcome === 'unknown_variety'
          ? 'Unknown rice variety'
          : (result.predictedVariety ?? 'Unknown');

  const outcomeEyebrow = !result
    ? ''
    : result.outcome === 'no_rice_detected'
      ? 'Rice-presence rejection'
      : result.outcome === 'unsuitable_image'
        ? 'Image quality rejection'
        : result.outcome === 'unknown_variety'
          ? 'Out-of-distribution rejection'
          : result.outcome === 'uncertain'
            ? 'Uncertain classification'
            : 'Predicted variety';

  return (
    <div className="gv-container py-6 md:py-10 space-y-6">
      <div role="status" aria-live="polite" aria-atomic="true" className="sr-only">
        {announcement}
      </div>

      <input
        ref={fileInputRef}
        type="file"
        accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
        aria-label="Upload rice photograph"
        className="sr-only"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void handleFile(f);
          e.target.value = '';
        }}
      />
      <input
        ref={cameraInputRef}
        type="file"
        accept="image/*"
        capture="environment"
        aria-label="Capture rice photograph with camera"
        className="sr-only"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void handleFile(f);
          e.target.value = '';
        }}
      />

      {(fileError || modelError) && (
        <div
          role="alert"
          className="flex items-start gap-2.5 p-3.5 rounded-[12px] border border-[var(--status-danger)] bg-[var(--status-danger-bg)] text-[var(--status-danger)] text-[13.5px]"
        >
          <AlertTriangle size={16} className="shrink-0 mt-0.5" aria-hidden="true" />
          <span>{fileError ?? modelError}</span>
        </div>
      )}

      <AnimatePresence mode="wait">
        {!imageUrl ? (
          <motion.section
            key="acquire"
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.98 }}
            transition={{ duration: 0.35, ease: MOTION_EASE.editorial }}
            className="space-y-6"
          >
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragging(false);
                const f = e.dataTransfer.files?.[0];
                if (f) void handleFile(f);
              }}
              className={[
                'relative min-h-[420px] rounded-[20px] bg-[#080C0A] text-[#FFFFFF] border flex flex-col items-center justify-center p-8 text-center gv-specimen-grid transition-colors',
                isDragging ? 'border-[#A3E635]' : 'border-[#DDE3DA]/15',
              ].join(' ')}
            >
              <div className="w-16 h-16 rounded-full border border-[#DDE3DA]/25 flex items-center justify-center mb-6">
                <Upload size={22} className="text-[#E8DFC8]" aria-hidden="true" />
              </div>
              <h1 className="font-display text-[clamp(1.6rem,3vw,2.2rem)] font-medium tracking-[-0.03em] !text-[#FFFFFF] m-0">
                Drop a rice photograph
              </h1>
              <p className="mt-2 text-[13.5px] text-[#8A948C] max-w-[38ch] m-0">
                JPEG, PNG, or WebP up to 12 MB. Processed locally.
              </p>

              <div className="mt-7 flex flex-wrap items-center justify-center gap-3">
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="rounded-full px-6 py-3 text-[13.5px] font-semibold bg-[#FAFAF7] text-[#111310] border-0 cursor-pointer hover:bg-[#E8DFC8] transition-colors"
                >
                  Choose file
                </button>
                <button
                  type="button"
                  onClick={() => cameraInputRef.current?.click()}
                  className="inline-flex items-center gap-2 rounded-full px-5 py-3 text-[13.5px] font-medium bg-[#171D19] text-[#DDE3DA] border border-[#DDE3DA]/20 cursor-pointer hover:border-[#DDE3DA]/45"
                >
                  <Camera size={15} aria-hidden="true" />
                  <span>Take photo</span>
                </button>
                <Link
                  to="/camera"
                  className="inline-flex items-center gap-2 rounded-full px-5 py-3 text-[13.5px] font-medium text-[#A3E635] border border-[#A3E635]/30 no-underline hover:border-[#A3E635]"
                >
                  <span>Live camera</span>
                </Link>
              </div>
            </div>

            <div className="gv-panel p-4">
              <SampleGalleryStrip onSelectSample={(s) => void handleSelectSample(s)} disabled={isRunning} />
            </div>
          </motion.section>
        ) : (
          <motion.section
            key="inspect"
            initial={{ clipPath: 'inset(4% 2% 4% 2% round 20px)', opacity: 0.35 }}
            animate={{ clipPath: 'inset(0% 0% 0% 0% round 20px)', opacity: 1 }}
            transition={{ duration: 0.52, ease: MOTION_EASE.editorial }}
            className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start"
          >
            <div className="lg:col-span-7 space-y-3">
              <div className="relative min-h-[380px] sm:min-h-[460px] rounded-[20px] bg-[#080C0A] border border-[var(--border-default)] overflow-hidden flex items-center justify-center gv-specimen-grid">
                <img
                  src={
                    viewMode === 'preprocessed' && result?.preprocessedDataUrl
                      ? result.preprocessedDataUrl
                      : imageUrl
                  }
                  alt={`Inspected photograph ${fileName}`}
                  className="max-h-[420px] w-auto object-contain transition-transform duration-200"
                  style={{
                    transform: `scale(${zoom})`,
                    imageRendering: viewMode === 'preprocessed' ? 'pixelated' : 'auto',
                  }}
                />

                {viewMode === 'gradcam' && result?.gradCamDataUrl && (
                  <img
                    src={result.gradCamDataUrl}
                    alt="Grad-CAM activation overlay"
                    className="absolute inset-0 w-full h-full object-contain pointer-events-none mix-blend-screen"
                    style={{ opacity: heatmapOpacity, transform: `scale(${zoom})` }}
                  />
                )}

                {isRunning && (
                  <div className="absolute inset-0 bg-[#080C0A]/65 flex flex-col items-center justify-center gap-3 overflow-hidden">
                    <div
                      aria-hidden="true"
                      className="rl-scan-beam absolute inset-x-0 top-0 h-[2px]"
                      style={{
                        background:
                          'linear-gradient(90deg, transparent 0%, #A3E635 50%, transparent 100%)',
                        boxShadow: '0 0 18px 2px rgba(163, 230, 53, 0.55)',
                      }}
                    />
                    <Loader2 size={22} className="animate-spin text-[#A3E635]" aria-hidden="true" />
                    <span className="font-mono-tech text-[12px] text-[#DDE3DA]">
                      {modelProgress?.label ?? 'Analyzing…'}
                    </span>
                  </div>
                )}

                <span className="absolute bottom-3 left-3 px-2.5 py-1 rounded-full bg-[#171D19]/85 border border-[#DDE3DA]/15 font-mono-tech text-[11px] text-[#DDE3DA]">
                  {fileName}
                </span>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3 px-1">
                <div className="flex items-center gap-1.5">
                  {(
                    [
                      { id: 'original', label: 'Original' },
                      { id: 'preprocessed', label: '96×96' },
                      { id: 'gradcam', label: 'Attention' },
                    ] as Array<{ id: ViewMode; label: string }>
                  ).map((tab) => {
                    const disabled =
                      (tab.id === 'preprocessed' && !result?.preprocessedDataUrl) ||
                      (tab.id === 'gradcam' && !result?.gradCamAvailable);
                    const active = viewMode === tab.id;
                    return (
                      <button
                        key={tab.id}
                        type="button"
                        disabled={disabled}
                        onClick={() => setViewMode(tab.id)}
                        className={[
                          'px-3 py-1.5 rounded-full text-[12.5px] font-medium border cursor-pointer disabled:opacity-35 disabled:cursor-not-allowed',
                          active
                            ? 'bg-[var(--btn-primary-bg)] text-[var(--btn-primary-text)] border-[var(--btn-primary-bg)]'
                            : 'bg-transparent text-[var(--text-secondary)] border-[var(--border-subtle)]',
                        ].join(' ')}
                      >
                        {tab.label}
                      </button>
                    );
                  })}
                </div>

                <div className="flex items-center gap-2">
                  {viewMode === 'gradcam' && (
                    <input
                      type="range"
                      aria-label="Attention overlay opacity"
                      min={0.2}
                      max={0.95}
                      step={0.05}
                      value={heatmapOpacity}
                      onChange={(e) => setHeatmapOpacity(Number(e.target.value))}
                      className="w-24 accent-[var(--color-forest)]"
                    />
                  )}
                  <button
                    type="button"
                    className="gv-btn-ghost h-8 w-8 p-0"
                    onClick={() => setZoom((z) => Math.max(0.75, Number((z - 0.25).toFixed(2))))}
                    aria-label="Zoom out"
                  >
                    <ZoomOut size={15} />
                  </button>
                  <span className="font-mono-tech text-[11.5px] text-[var(--text-muted)]">
                    {Math.round(zoom * 100)}%
                  </span>
                  <button
                    type="button"
                    className="gv-btn-ghost h-8 w-8 p-0"
                    onClick={() => setZoom((z) => Math.min(3, Number((z + 0.25).toFixed(2))))}
                    aria-label="Zoom in"
                  >
                    <ZoomIn size={15} />
                  </button>
                </div>
              </div>
            </div>

            <div className="lg:col-span-5 space-y-6 lg:pt-2">
              {result ? (
                <motion.div
                  initial={{ opacity: 0, y: 12 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: 0.42, ease: MOTION_EASE.editorial }}
                  className="space-y-6"
                >
                  <div className="space-y-2 border-b border-[var(--border-subtle)] pb-5">
                    <span className="gv-eyebrow block">{outcomeEyebrow}</span>
                    <MaskedHeadline
                      text={outcomeTitle}
                      as="h1"
                      delay={0.04}
                      className="font-display text-[clamp(2.1rem,4vw,3.2rem)] font-semibold leading-none tracking-[-0.04em] m-0"
                    />
                    <div className="flex items-baseline gap-4 pt-1 flex-wrap">
                      {(result.outcome === 'identified' || result.outcome === 'uncertain') && (
                        <span
                          className="font-mono-tech text-[22px] font-medium"
                          style={{
                            color:
                              result.outcome === 'uncertain'
                                ? 'var(--status-warn)'
                                : 'var(--status-ok)',
                          }}
                        >
                          {formatPercent(result.confidence, 1)}
                        </span>
                      )}
                      <span className="font-mono-tech text-[12px] text-[var(--text-muted)]">
                        {formatMs(result.processingDurationMs)}
                      </span>
                    </div>
                  </div>

                  {result.warnings.length > 0 && (
                    <div
                      role="note"
                      className="p-4 rounded-[12px] border text-[13px] space-y-1.5"
                      style={{
                        borderColor:
                          result.outcome === 'no_rice_detected' || result.outcome === 'unsuitable_image'
                            ? 'var(--status-danger)'
                            : 'var(--status-warn)',
                        backgroundColor:
                          result.outcome === 'no_rice_detected' || result.outcome === 'unsuitable_image'
                            ? 'var(--status-danger-bg)'
                            : 'var(--status-warn-bg)',
                      }}
                    >
                      <p
                        className="font-semibold m-0 flex items-center gap-1.5"
                        style={{
                          color:
                            result.outcome === 'no_rice_detected' || result.outcome === 'unsuitable_image'
                              ? 'var(--status-danger)'
                              : 'var(--status-warn)',
                        }}
                      >
                        <AlertTriangle size={14} aria-hidden="true" />
                        <span>{outcomeEyebrow}</span>
                      </p>
                      <ul className="pl-4 m-0 space-y-0.5 text-[var(--text-primary)]">
                        {result.warnings.slice(0, 3).map((w) => (
                          <li key={w}>{w}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {result.scores.length > 0 && (
                    <Top5ConfidenceChart
                      scores={result.scores}
                      outcome={result.outcome}
                      ricePresenceScore={result.ricePresenceScore}
                      maxCosineSimilarity={result.maxCosineSimilarity}
                    />
                  )}

                  {result.predictedVariety && varietiesMap[result.predictedVariety] && (
                    <div className="flex items-center gap-3.5 p-3 rounded-[12px] border border-[var(--border-subtle)] bg-[var(--bg-surface)]">
                      <img
                        src={varietiesMap[result.predictedVariety].image}
                        alt={`${result.predictedVariety} verified reference specimen`}
                        className="w-12 h-12 rounded-[8px] object-cover bg-[#080C0A] shrink-0"
                      />
                      <div className="min-w-0 flex-1">
                        <span className="gv-eyebrow block">Reference specimen</span>
                        <span className="font-display text-[14.5px] font-semibold text-[var(--text-primary)] truncate block">
                          {result.predictedVariety}
                        </span>
                      </div>
                      <Link
                        to={`/varieties?variety=${encodeURIComponent(varietiesMap[result.predictedVariety].id)}`}
                        className="text-[12.5px] font-medium text-[var(--text-accent)] hover:underline no-underline shrink-0"
                      >
                        View
                      </Link>
                    </div>
                  )}

                  <div className="flex flex-wrap gap-2.5 pt-2">
                    {result.outcome === 'identified' && result.predictedVariety && (
                      <>
                        <button
                          type="button"
                          onClick={() => void handleSave()}
                          disabled={savedId === result.id}
                          className="gv-btn-primary"
                        >
                          <BookmarkCheck size={15} aria-hidden="true" />
                          <span>{savedId === result.id ? 'Saved' : 'Save'}</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => exportInferenceJson(result)}
                          className="gv-btn-secondary"
                        >
                          <Download size={14} aria-hidden="true" />
                          <span>Export</span>
                        </button>
                      </>
                    )}
                    <button
                      type="button"
                      onClick={handleIdentifyAnother}
                      className="gv-btn-ghost border border-[var(--border-subtle)]"
                    >
                      <RotateCcw size={14} aria-hidden="true" />
                      <span>Identify another</span>
                    </button>
                  </div>
                </motion.div>
              ) : (
                <div className="py-12 text-[14px] text-[var(--text-muted)]">
                  {isRunning ? 'Inspecting specimen…' : 'Ready.'}
                </div>
              )}
            </div>
          </motion.section>
        )}
      </AnimatePresence>
    </div>
  );
}
