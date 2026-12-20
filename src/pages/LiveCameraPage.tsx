import { useCallback, useEffect, useRef, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { motion } from 'motion/react';
import {
  AlertTriangle,
  ArrowLeft,
  BookmarkCheck,
  Camera,
  Pause,
  Play,
  RefreshCw,
  Upload,
} from 'lucide-react';
import { modelService } from '@/inference/modelService';
import { saveHistoryRecord } from '@/storage/historyDb';
import { createThumbnailDataUrl } from '@/utils/imageQuality';
import { formatMs, formatPercent } from '@/utils/format';
import { MOTION_EASE } from '@/utils/motion';
import { Top5ConfidenceChart } from '@/components/Top5ConfidenceChart';
import type { InferenceResult } from '@/types/grainvision';

const EMA_ALPHA = 0.45;

export function LiveCameraPage() {
  const navigate = useNavigate();
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const timerRef = useRef<number | null>(null);
  const busyRef = useRef(false);
  const emaProbsRef = useRef<number[] | null>(null);
  const lastImgRef = useRef<HTMLImageElement | null>(null);
  const lastAnnouncedKeyRef = useRef<string>('');
  const candidateStreakRef = useRef<{ variety: string; count: number }>({ variety: '', count: 0 });
  const lockedVarietyRef = useRef<string | null>(null);

  const [facing, setFacing] = useState<'environment' | 'user'>('environment');
  const [status, setStatus] = useState<'starting' | 'active' | 'paused' | 'error'>('starting');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [modelReadyLabel, setModelReadyLabel] = useState<string>('Loading models…');
  const [liveResult, setLiveResult] = useState<InferenceResult | null>(null);
  const [stabilizedVariety, setStabilizedVariety] = useState<string | null>(null);
  const [stabilizedConfidence, setStabilizedConfidence] = useState<number>(0);
  const [capturedSnapshotUrl, setCapturedSnapshotUrl] = useState<string | null>(null);
  const [savedId, setSavedId] = useState<string | null>(null);
  const [liveAnnouncement, setLiveAnnouncement] = useState<string>('');

  const stopStream = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    busyRef.current = false;
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  const startStream = useCallback(
    async (targetFacing: 'environment' | 'user') => {
      stopStream();
      setStatus('starting');
      setErrorMsg(null);
      setCapturedSnapshotUrl(null);
      setSavedId(null);
      setLiveResult(null);
      setStabilizedVariety(null);
      emaProbsRef.current = null;

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setStatus('error');
        setErrorMsg('Camera access is unavailable in this browser.');
        return;
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: targetFacing },
            width: { ideal: 1280 },
            height: { ideal: 720 },
          },
          audio: false,
        });
        streamRef.current = stream;
        setFacing(targetFacing);
        setStatus('active');
        requestAnimationFrame(() => {
          if (videoRef.current && streamRef.current) {
            videoRef.current.srcObject = streamRef.current;
            void videoRef.current.play().catch(() => {
              // muted + playsInline handles autoplay
            });
          }
        });
      } catch (err) {
        setStatus('error');
        if (err instanceof DOMException && err.name === 'NotAllowedError') {
          setErrorMsg('Camera permission denied. Allow camera access or upload a photograph.');
        } else if (err instanceof DOMException && err.name === 'NotFoundError') {
          setErrorMsg('No camera detected on this device. Upload a photograph instead.');
        } else {
          setErrorMsg(err instanceof Error ? err.message : 'Unable to start camera.');
        }
      }
    },
    [stopStream],
  );

  useEffect(() => {
    void startStream('environment');
    return () => {
      stopStream();
    };
  }, [startStream, stopStream]);

  // Continuous CNN inference + immediate non-rice rejection + EMA prediction stabilization
  useEffect(() => {
    if (status !== 'active') {
      if (timerRef.current !== null) {
        window.clearInterval(timerRef.current);
        timerRef.current = null;
      }
      return;
    }

    let cancelled = false;
    const step = async () => {
      if (cancelled || busyRef.current) return;
      const video = videoRef.current;
      if (!video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) return;

      busyRef.current = true;
      try {
        const meta = await modelService.ensureLoaded((p) => {
          if (!cancelled) setModelReadyLabel(p.label);
        });
        if (!cancelled) setModelReadyLabel('');

        const side = Math.min(video.videoWidth, video.videoHeight);
        const sx = Math.floor((video.videoWidth - side) / 2);
        const sy = Math.floor((video.videoHeight - side) / 2);
        const off = document.createElement('canvas');
        off.width = side;
        off.height = side;
        const ctx = off.getContext('2d');
        if (!ctx) return;
        ctx.drawImage(video, sx, sy, side, side, 0, 0, side, side);

        const dataUrl = off.toDataURL('image/jpeg', 0.88);
        const img = await new Promise<HTMLImageElement>((resolve, reject) => {
          const el = new Image();
          el.onload = () => resolve(el);
          el.onerror = () => reject(new Error('Frame decode failed'));
          el.src = dataUrl;
        });
        if (cancelled) return;

        lastImgRef.current = img;
        const res = await modelService.classifyImage(
          img,
          { name: `ricelens-cam-${Date.now()}.jpg`, size: Math.round(dataUrl.length * 0.75), type: 'image/jpeg' },
          { computeGradCam: false },
        );
        if (cancelled) return;

        // Immediate stale-result removal on non-rice / unsuitable / unknown
        if (res.outcome === 'no_rice_detected' || res.outcome === 'unsuitable_image' || res.outcome === 'unknown_variety') {
          emaProbsRef.current = null;
          candidateStreakRef.current = { variety: '', count: 0 };
          lockedVarietyRef.current = null;
          setStabilizedVariety(null);
          setStabilizedConfidence(0);
          setLiveResult(res);
          setSavedId(null);
          const key = `${res.outcome}:`;
          if (lastAnnouncedKeyRef.current !== key) {
            lastAnnouncedKeyRef.current = key;
            setLiveAnnouncement(
              res.outcome === 'no_rice_detected'
                ? 'No rice detected in frame.'
                : res.outcome === 'unsuitable_image'
                  ? 'Unsuitable image quality.'
                  : 'Unknown or unsupported rice variety.',
            );
          }
          return;
        }

        // EMA smoothing across canonical class order
        const orderedProbs = meta.classes.map(
          (v) => res.scores.find((s) => s.variety === v)?.probability ?? 0,
        );
        if (!emaProbsRef.current || emaProbsRef.current.length !== orderedProbs.length) {
          emaProbsRef.current = orderedProbs;
        } else {
          emaProbsRef.current = emaProbsRef.current.map(
            (prev, idx) => EMA_ALPHA * orderedProbs[idx] + (1 - EMA_ALPHA) * prev,
          );
        }

        let bestIdx = 0;
        for (let i = 1; i < emaProbsRef.current.length; i++) {
          if (emaProbsRef.current[i] > emaProbsRef.current[bestIdx]) bestIdx = i;
        }
        const candidateVariety = meta.classes[bestIdx];
        const bestConf = emaProbsRef.current[bestIdx];

        // Consecutive-frame hysteresis: require 2 consecutive frames to switch away from an existing prediction
        if (candidateStreakRef.current.variety === candidateVariety) {
          candidateStreakRef.current.count += 1;
        } else {
          candidateStreakRef.current = { variety: candidateVariety, count: 1 };
        }
        const bestVariety =
          lockedVarietyRef.current &&
          lockedVarietyRef.current !== candidateVariety &&
          candidateStreakRef.current.count < 2
            ? lockedVarietyRef.current
            : candidateVariety;
        lockedVarietyRef.current = bestVariety;

        setStabilizedVariety(bestVariety);
        setStabilizedConfidence(bestConf);
        setLiveResult(res);
        setSavedId(null);
        const key = `${res.outcome}:${bestVariety}`;
        if (lastAnnouncedKeyRef.current !== key) {
          lastAnnouncedKeyRef.current = key;
          setLiveAnnouncement(
            res.outcome === 'uncertain'
              ? `Uncertain match: ${bestVariety} at ${(bestConf * 100).toFixed(0)} percent.`
              : `Identified ${bestVariety} at ${(bestConf * 100).toFixed(0)} percent confidence.`,
          );
        }
      } catch (err) {
        if (!cancelled) {
          setErrorMsg(err instanceof Error ? err.message : 'Inference error.');
        }
      } finally {
        busyRef.current = false;
      }
    };

    void step();
    timerRef.current = window.setInterval(() => {
      void step();
    }, 650);

    return () => {
      cancelled = true;
      if (timerRef.current !== null) {
        window.clearInterval(timerRef.current);
        timerRef.current = null;
      }
    };
  }, [status]);

  const handleCapture = async () => {
    const video = videoRef.current;
    if (!video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) return;

    const side = Math.min(video.videoWidth, video.videoHeight);
    const sx = Math.floor((video.videoWidth - side) / 2);
    const sy = Math.floor((video.videoHeight - side) / 2);
    const canvas = document.createElement('canvas');
    canvas.width = side;
    canvas.height = side;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.drawImage(video, sx, sy, side, side, 0, 0, side, side);

    const blob = await new Promise<Blob | null>((resolve) =>
      canvas.toBlob((b) => resolve(b), 'image/jpeg', 0.94),
    );
    if (!blob) return;

    const url = URL.createObjectURL(blob);
    setCapturedSnapshotUrl(url);
    setStatus('paused');
    stopStream();

    const file = new File([blob], `ricelens-capture-${Date.now()}.jpg`, { type: 'image/jpeg' });
    navigate('/inspect', { state: { capturedFile: file } });
  };

  const handleSaveLive = async () => {
    if (!liveResult || !lastImgRef.current || !stabilizedVariety) return;
    const thumb = createThumbnailDataUrl(lastImgRef.current, 160);
    await saveHistoryRecord({
      id: liveResult.id,
      fileName: liveResult.fileName,
      thumbnailDataUrl: thumb,
      predictedVariety: stabilizedVariety,
      outcome: liveResult.outcome,
      ricePresenceScore: liveResult.ricePresenceScore,
      scores: liveResult.scores.slice(0, 5),
      confidence: stabilizedConfidence || liveResult.confidence,
      uncertaintyReasons: liveResult.uncertainty.reasons,
      qualityStatus: liveResult.quality.suitabilityStatus,
      qualityWarnings: liveResult.quality.warnings,
      timestamp: liveResult.timestamp,
      modelVersion: liveResult.modelVersion,
      processingDurationMs: liveResult.processingDurationMs,
      reviewStatus: liveResult.uncertainty.requiresReview ? 'review_required' : 'auto_accepted',
      source: 'camera',
    });
    setSavedId(liveResult.id);
  };

  const hudHeadline = !liveResult
    ? null
    : liveResult.outcome === 'no_rice_detected'
      ? 'No rice detected'
      : liveResult.outcome === 'unsuitable_image'
        ? 'Unsuitable image'
        : liveResult.outcome === 'unknown_variety'
          ? 'Unknown rice variety'
          : (stabilizedVariety ?? liveResult.predictedVariety);

  return (
    <motion.div
      initial={{ clipPath: 'circle(8% at 50% 50%)', opacity: 0.4 }}
      animate={{ clipPath: 'circle(120% at 50% 50%)', opacity: 1 }}
      transition={{ duration: 0.6, ease: MOTION_EASE.editorial }}
      className="relative min-h-screen w-full bg-[#080C0A] text-[#FFFFFF] flex flex-col justify-between overflow-hidden"
    >
      <div role="status" aria-live="polite" aria-atomic="true" className="sr-only">
        {liveAnnouncement}
      </div>
      {/* Top Optical Bar */}
      <div className="relative z-20 flex items-center justify-between px-4 sm:px-6 pt-4 pb-3 bg-gradient-to-b from-[#080C0A]/90 to-transparent">
        <Link
          to="/"
          onClick={stopStream}
          className="inline-flex items-center gap-2 rounded-full px-3.5 py-2 text-[13px] font-medium bg-[#171D19]/85 border border-[#DDE3DA]/15 text-[#DDE3DA] no-underline hover:border-[#DDE3DA]/40"
        >
          <ArrowLeft size={15} aria-hidden="true" />
          <span>RiceLens</span>
        </Link>

        <div className="flex items-center gap-2">
          {status === 'active' && (
            <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-[#171D19]/85 border border-[#A3E635]/35 font-mono-tech text-[11px] text-[#A3E635]">
              <span className="w-1.5 h-1.5 rounded-full bg-[#A3E635] animate-pulse" aria-hidden="true" />
              <span>{modelReadyLabel || 'LIVE'}</span>
            </span>
          )}
          <button
            type="button"
            onClick={() => void startStream(facing === 'environment' ? 'user' : 'environment')}
            className="inline-flex items-center justify-center h-9 w-9 rounded-full bg-[#171D19]/85 border border-[#DDE3DA]/18 text-[#DDE3DA] cursor-pointer hover:border-[#DDE3DA]/45"
            aria-label="Switch camera"
          >
            <RefreshCw size={15} />
          </button>
        </div>
      </div>

      {/* Center Live Feed + Optical Rings */}
      <div className="absolute inset-0 flex items-center justify-center">
        {status === 'error' ? (
          <div className="relative z-20 max-w-md mx-4 p-7 rounded-[18px] bg-[#171D19] border border-[#DDE3DA]/15 text-center space-y-5">
            <AlertTriangle size={28} className="mx-auto text-[#C58B24]" aria-hidden="true" />
            <p className="text-[14.5px] text-[#DDE3DA] m-0 leading-relaxed">{errorMsg}</p>
            <div className="flex flex-wrap justify-center gap-3">
              <button
                type="button"
                onClick={() => void startStream(facing)}
                className="rounded-full px-5 py-2.5 text-[13.5px] font-semibold bg-[#FFFFFF] text-[#080C0A] border-0 cursor-pointer"
              >
                Retry camera
              </button>
              <Link
                to="/inspect"
                className="inline-flex items-center gap-2 rounded-full px-5 py-2.5 text-[13.5px] font-medium border border-[#DDE3DA]/25 text-[#DDE3DA] no-underline"
              >
                <Upload size={14} aria-hidden="true" />
                <span>Upload photo</span>
              </Link>
            </div>
          </div>
        ) : (
          <>
            {capturedSnapshotUrl ? (
              <img
                src={capturedSnapshotUrl}
                alt="Captured camera frame"
                className="w-full h-full object-cover"
              />
            ) : (
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                className="w-full h-full object-cover"
              />
            )}

            <div
              aria-hidden="true"
              className="pointer-events-none absolute inset-0 flex items-center justify-center"
            >
              <div className="relative w-64 h-64 sm:w-80 sm:h-80 rounded-full border border-[#DDE3DA]/28 shadow-[0_0_0_9999px_rgba(8,12,10,0.45)] flex items-center justify-center overflow-hidden">
                <div className="w-48 h-48 sm:w-60 sm:h-60 rounded-full border border-[#DDE3DA]/16" />
                {status === 'active' && (
                  <div
                    className="rl-scan-beam absolute inset-x-0 top-0 h-[1.5px]"
                    style={{
                      background:
                        'linear-gradient(90deg, transparent, #A3E635 50%, transparent)',
                      boxShadow: '0 0 14px 1px rgba(163, 230, 53, 0.55)',
                    }}
                  />
                )}
              </div>
            </div>
          </>
        )}
      </div>

      {/* Bottom Stabilized Prediction & Thumb-Accessible Shutter Controls */}
      <div
        className="relative z-20 px-4 sm:px-6 pt-6 bg-gradient-to-t from-[#080C0A] via-[#080C0A]/85 to-transparent space-y-4"
        style={{ paddingBottom: 'max(1.5rem, env(safe-area-inset-bottom))' }}
      >
        {liveResult && hudHeadline && (
          <div className="max-w-lg mx-auto rounded-[16px] bg-[#171D19]/92 border border-[#DDE3DA]/15 px-5 py-3.5 space-y-3">
            <div className="flex items-center justify-between gap-4">
              <div className="min-w-0">
                <div className="flex items-center gap-2.5 flex-wrap">
                  <span
                    className="font-display text-[22px] sm:text-[26px] font-semibold tracking-[-0.03em] leading-none"
                    style={{
                      color:
                        liveResult.outcome === 'no_rice_detected' || liveResult.outcome === 'unsuitable_image'
                          ? '#C64242'
                          : liveResult.outcome === 'unknown_variety' || liveResult.outcome === 'uncertain'
                            ? '#C58B24'
                            : '#FFFFFF',
                    }}
                  >
                    {hudHeadline}
                  </span>
                </div>
                <p className="font-mono-tech text-[11.5px] text-[#8A948C] m-0 mt-1">
                  {liveResult.outcome === 'identified' || liveResult.outcome === 'uncertain'
                    ? `${formatPercent(stabilizedConfidence || liveResult.confidence, 1)} · ${formatMs(liveResult.processingDurationMs)}`
                    : `Presence ${(liveResult.ricePresenceScore * 100).toFixed(0)}% · ${formatMs(liveResult.processingDurationMs)}`}
                </p>
              </div>

              {stabilizedVariety && (liveResult.outcome === 'identified' || liveResult.outcome === 'uncertain') && (
                <button
                  type="button"
                  onClick={() => void handleSaveLive()}
                  disabled={savedId === liveResult.id}
                  className="shrink-0 inline-flex items-center gap-1.5 rounded-full px-4 py-2 text-[12.5px] font-medium bg-[#193C30] text-[#FFFFFF] border border-[#A9B69A]/35 cursor-pointer disabled:opacity-60"
                >
                  <BookmarkCheck size={14} aria-hidden="true" />
                  <span>{savedId === liveResult.id ? 'Saved' : 'Save'}</span>
                </button>
              )}
            </div>

            {liveResult.scores.length > 0 && (
              <Top5ConfidenceChart
                variant="optical"
                scores={liveResult.scores}
                outcome={liveResult.outcome}
                ricePresenceScore={liveResult.ricePresenceScore}
                maxCosineSimilarity={liveResult.maxCosineSimilarity}
              />
            )}
          </div>
        )}

        <div className="max-w-lg mx-auto flex items-center justify-center gap-5">
          <button
            type="button"
            disabled={status === 'starting' || status === 'error'}
            onClick={() => setStatus((s) => (s === 'active' ? 'paused' : 'active'))}
            className="inline-flex items-center gap-2 rounded-full px-4 py-2.5 text-[13px] font-medium bg-[#171D19] border border-[#DDE3DA]/20 text-[#DDE3DA] cursor-pointer disabled:opacity-40"
          >
            {status === 'active' ? <Pause size={14} /> : <Play size={14} />}
            <span>{status === 'active' ? 'Pause' : 'Resume'}</span>
          </button>

          <button
            type="button"
            disabled={status === 'starting' || status === 'error'}
            onClick={() => void handleCapture()}
            aria-label="Capture frame for detailed inspection"
            className="h-16 w-16 rounded-full bg-[#FFFFFF] border-4 border-[#171D19] ring-2 ring-[#DDE3DA]/60 flex items-center justify-center text-[#080C0A] cursor-pointer hover:scale-105 transition-transform disabled:opacity-40"
          >
            <Camera size={22} />
          </button>

          <Link
            to="/inspect"
            onClick={stopStream}
            className="inline-flex items-center gap-2 rounded-full px-4 py-2.5 text-[13px] font-medium bg-[#171D19] border border-[#DDE3DA]/20 text-[#DDE3DA] no-underline"
          >
            <Upload size={14} />
            <span>Upload</span>
          </Link>
        </div>
      </div>
    </motion.div>
  );
}
