import { useEffect, useRef, useState } from 'react';
import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';

gsap.registerPlugin(ScrollTrigger);

interface ScrollVideoStageProps {
  webmSrc: string;
  mp4Src: string;
  posterSrc: string;
  alt: string;
  mode: 'ambient' | 'scrub';
  scrubTriggerSelector?: string;
  className?: string;
}

/**
 * Dual-format (WebM + MP4) video stage with:
 *   - `ambient` mode: smooth muted loop for opening paddy-field wind footage
 *   - `scrub` mode: ScrollTrigger-synchronized currentTime playback
 *   - Automatic poster <img> fallback for prefers-reduced-motion & mobile data-saver
 */
export function ScrollVideoStage({
  webmSrc,
  mp4Src,
  posterSrc,
  alt,
  mode,
  scrubTriggerSelector,
  className = '',
}: ScrollVideoStageProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [useStaticFallback, setUseStaticFallback] = useState<boolean>(() => {
    if (typeof window === 'undefined') return true;
    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    const saveData = (navigator as Navigator & { connection?: { saveData?: boolean } }).connection
      ?.saveData;
    return Boolean(reduced || saveData);
  });

  useEffect(() => {
    if (useStaticFallback) return;
    const video = videoRef.current;
    if (!video) return;

    if (mode === 'ambient') {
      void video.play().catch(() => {
        // Autoplay blocked or unavailable -> poster remains visible cleanly
      });
      return;
    }

    // Scroll-controlled playback for desktop/capable viewports; ambient gentle loop on narrow mobile
    const isNarrowMobile = window.innerWidth < 640;
    if (isNarrowMobile) {
      void video.play().catch(() => {});
      return;
    }

    let triggerInstance: ScrollTrigger | null = null;
    const bindScrub = () => {
      const duration = video.duration;
      if (!Number.isFinite(duration) || duration <= 0) return;
      video.pause();
      const triggerEl = scrubTriggerSelector
        ? document.querySelector(scrubTriggerSelector)
        : video.parentElement;
      if (!triggerEl) return;

      triggerInstance = ScrollTrigger.create({
        trigger: triggerEl,
        start: 'top 80%',
        end: 'bottom 20%',
        scrub: 0.35,
        onUpdate: (self) => {
          const targetTime = Math.min(duration - 0.05, Math.max(0, self.progress * (duration - 0.05)));
          if (Math.abs(video.currentTime - targetTime) > 0.03) {
            video.currentTime = targetTime;
          }
        },
      });
    };

    if (video.readyState >= 1) {
      bindScrub();
    } else {
      video.addEventListener('loadedmetadata', bindScrub, { once: true });
    }

    return () => {
      video.removeEventListener('loadedmetadata', bindScrub);
      triggerInstance?.kill();
    };
  }, [mode, scrubTriggerSelector, useStaticFallback]);

  if (useStaticFallback) {
    return (
      <img
        src={posterSrc}
        alt={alt}
        className={`w-full h-full object-cover ${className}`}
      />
    );
  }

  return (
    <video
      ref={videoRef}
      poster={posterSrc}
      muted
      playsInline
      loop={mode === 'ambient'}
      autoPlay={mode === 'ambient'}
      preload="metadata"
      aria-label={alt}
      onError={() => setUseStaticFallback(true)}
      className={`w-full h-full object-cover ${className}`}
    >
      <source src={webmSrc} type="video/webm" />
      <source src={mp4Src} type="video/mp4" />
    </video>
  );
}
