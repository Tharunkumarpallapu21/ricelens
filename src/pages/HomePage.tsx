import { useCallback, useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { ArrowRight, Camera, ScanLine, Upload } from 'lucide-react';
import { CinematicHeadline } from '@/components/CinematicHeadline';
import { ScrollVideoStage } from '@/components/ScrollVideoStage';

gsap.registerPlugin(ScrollTrigger);

const FIVE_VARIETIES = [
  { id: 'arborio', name: 'Arborio', image: '/images/atlas/arborio-1.jpg' },
  { id: 'basmati', name: 'Basmati', image: '/images/atlas/basmati-1.jpg' },
  { id: 'ipsala', name: 'Ipsala', image: '/images/atlas/ipsala-1.jpg' },
  { id: 'jasmine', name: 'Jasmine', image: '/images/atlas/jasmine-1.jpg' },
  { id: 'karacadag', name: 'Karacadag', image: '/images/atlas/karacadag-1.jpg' },
] as const;

/**
 * Phase 3 — Cinematic Refinement.
 * Full-bleed opening under transparent floating nav, GSAP ScrollTrigger pinned
 * desktop storytelling chapters, zero duplicate branding or redundant hero links,
 * and immediate Live camera / Upload photo access.
 */
export function HomePage() {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [activeIdx, setActiveIdx] = useState(1); // Basmati default
  const [heroTyped, setHeroTyped] = useState<boolean>(() => {
    if (typeof window === 'undefined') return true;
    return Boolean(window.matchMedia?.('(prefers-reduced-motion: reduce)').matches);
  });
  const handleHeroComplete = useCallback(() => setHeroTyped(true), []);
  const activeVariety = FIVE_VARIETIES[activeIdx];

  useEffect(() => {
    const root = rootRef.current;
    if (!root) return;

    const mm = gsap.matchMedia();

    mm.add('(min-width: 1024px) and (prefers-reduced-motion: no-preference)', () => {
      const macroSection = root.querySelector<HTMLElement>('[data-macro-section]');
      const macroFrame = root.querySelector<HTMLElement>('[data-macro-frame]');
      if (macroSection && macroFrame) {
        gsap.fromTo(
          macroFrame,
          { scale: 0.93, borderRadius: '28px' },
          {
            scale: 1,
            borderRadius: '18px',
            ease: 'none',
            scrollTrigger: {
              trigger: macroSection,
              start: 'top top',
              end: '+=60%',
              pin: true,
              scrub: 0.5,
              anticipatePin: 1,
            },
          },
        );
      }

      const scanSection = root.querySelector<HTMLElement>('[data-scan-section]');
      const scanBeam = root.querySelector<HTMLElement>('[data-scan-beam]');
      if (scanSection && scanBeam) {
        gsap.fromTo(
          scanBeam,
          { top: '8%' },
          {
            top: '90%',
            ease: 'none',
            scrollTrigger: {
              trigger: scanSection,
              start: 'top top',
              end: '+=55%',
              pin: true,
              scrub: 0.4,
              anticipatePin: 1,
            },
          },
        );
      }
    });

    mm.add('(max-width: 1023px) and (prefers-reduced-motion: no-preference)', () => {
      const scanBeam = root.querySelector<HTMLElement>('[data-scan-beam]');
      if (scanBeam) {
        gsap.fromTo(
          scanBeam,
          { top: '10%' },
          {
            top: '88%',
            ease: 'none',
            scrollTrigger: {
              trigger: '[data-scan-section]',
              start: 'top 75%',
              end: 'bottom 30%',
              scrub: 0.4,
            },
          },
        );
      }
    });

    return () => mm.revert();
  }, []);

  return (
    <div ref={rootRef} className="overflow-x-clip">
      {/* 1. CINEMATIC PADDY-FIELD OPENING */}
      <section className="relative min-h-screen flex items-center justify-center bg-[#080C0A] text-[#FFFFFF] overflow-hidden pt-16">
        <div className="absolute inset-0">
          <ScrollVideoStage
            webmSrc="/videos/paddy-wind.webm"
            mp4Src="/videos/paddy-wind.mp4"
            posterSrc="/videos/paddy-wind-poster.jpg"
            alt="Rice paddy field moving in the wind"
            mode="ambient"
          />
          <div aria-hidden="true" className="absolute inset-0 bg-[#080C0A]/56" />
        </div>

        <div className="gv-container relative z-10 py-16 flex flex-col items-center text-center">
          <CinematicHeadline
            text="It begins with a grain."
            as="h1"
            immediate
            charDelayMs={45}
            onComplete={handleHeroComplete}
            className="font-display text-[clamp(2.85rem,7.4vw,6.25rem)] leading-[1.01] font-semibold tracking-[-0.04em] text-[#FFFFFF] m-0 max-w-4xl"
          />

          <div
            className={[
              'mt-10 flex flex-wrap items-center justify-center gap-3.5 transition-opacity duration-500',
              heroTyped ? 'opacity-100' : 'opacity-0',
            ].join(' ')}
          >
            <Link
              to="/camera"
              className="inline-flex items-center justify-center gap-2 rounded-full px-7 py-3.5 min-h-[48px] text-[14.5px] font-semibold bg-[#FFFFFF] text-[#080C0A] no-underline hover:bg-[#E8DFC8] hover:-translate-y-0.5 active:scale-[0.98] transition-[transform,background-color] duration-200"
            >
              <Camera size={16} strokeWidth={1.85} aria-hidden="true" />
              <span>Live camera</span>
            </Link>
            <Link
              to="/inspect"
              className="inline-flex items-center justify-center gap-2 rounded-full px-7 py-3.5 min-h-[48px] text-[14.5px] font-medium bg-[#080C0A]/70 text-[#FFFFFF] border border-[#DDE3DA]/30 no-underline hover:border-[#FFFFFF] hover:-translate-y-0.5 active:scale-[0.98] backdrop-blur-sm transition-[transform,border-color] duration-200"
            >
              <Upload size={16} strokeWidth={1.8} aria-hidden="true" />
              <span>Upload photo</span>
            </Link>
          </div>
        </div>
      </section>

      {/* 2. MACRO RICE GRAIN TRANSFORMATION (PINNED ON DESKTOP + SCROLL-SCRUBBED VIDEO) */}
      <section
        data-macro-section
        className="min-h-screen py-20 md:py-24 flex items-center border-t border-[var(--border-subtle)] bg-[var(--bg-page)]"
      >
        <div className="gv-container w-full space-y-8">
          <CinematicHeadline
            text="Look closer."
            as="h2"
            className="font-display text-[clamp(2.4rem,5.5vw,4.5rem)] leading-[1.02] font-semibold tracking-[-0.04em] m-0"
          />

          <div
            data-macro-frame
            className="relative aspect-[16/9] max-h-[68vh] w-full overflow-hidden rounded-[20px] bg-[#080C0A] border border-[var(--border-subtle)]"
          >
            <ScrollVideoStage
              webmSrc="/videos/rice-macro.webm"
              mp4Src="/videos/rice-macro.mp4"
              posterSrc="/videos/rice-macro-poster.jpg"
              alt="Macro transformation across rice grain cultivars"
              mode="scrub"
              scrubTriggerSelector="[data-macro-section]"
            />
          </div>
        </div>
      </section>

      {/* 3. FIVE RICE VARIETIES */}
      <section className="min-h-[85vh] py-20 md:py-28 flex items-center border-t border-[var(--border-subtle)] bg-[var(--bg-surface-subtle)]">
        <div className="gv-container w-full space-y-10">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <CinematicHeadline
              text="Every grain has an identity."
              as="h2"
              className="font-display text-[clamp(2.2rem,5vw,4rem)] leading-[1.04] font-semibold tracking-[-0.04em] m-0 max-w-3xl"
            />
            <Link
              to="/varieties"
              className="inline-flex items-center gap-1.5 text-[14px] font-medium text-[var(--text-accent)] hover:underline no-underline"
            >
              <span>All 87 varieties</span>
              <ArrowRight size={14} aria-hidden="true" />
            </Link>
          </div>

          <div role="tablist" aria-label="Five rice varieties" className="flex flex-wrap gap-2.5">
            {FIVE_VARIETIES.map((v, idx) => {
              const selected = idx === activeIdx;
              return (
                <button
                  key={v.id}
                  type="button"
                  role="tab"
                  aria-selected={selected}
                  onClick={() => setActiveIdx(idx)}
                  className={[
                    'px-5 py-2.5 rounded-full text-[14px] font-medium border cursor-pointer',
                    selected
                      ? 'bg-[var(--btn-primary-bg)] text-[var(--btn-primary-text)] border-[var(--btn-primary-bg)]'
                      : 'bg-[var(--bg-surface)] text-[var(--text-primary)] border-[var(--border-default)] hover:border-[var(--border-strong)]',
                  ].join(' ')}
                >
                  {v.name}
                </button>
              );
            })}
          </div>

          <div className="relative aspect-[16/9] max-h-[60vh] w-full overflow-hidden rounded-[20px] bg-[#080C0A] border border-[var(--border-subtle)]">
            <img
              key={activeVariety.id}
              src={activeVariety.image}
              alt={`${activeVariety.name} macro grain specimen`}
              className="w-full h-full object-cover"
            />
          </div>
        </div>
      </section>

      {/* 4. ILLUSTRATIVE AI SCANNING STAGE (PINNED ON DESKTOP) */}
      <section
        data-scan-section
        className="min-h-screen py-20 md:py-24 flex items-center bg-[#080C0A] text-[#FFFFFF] border-t border-[#DDE3DA]/12"
      >
        <div className="gv-container w-full grid grid-cols-1 lg:grid-cols-12 gap-10 items-center">
          <div className="lg:col-span-5">
            <CinematicHeadline
              text="See beyond the surface."
              as="h2"
              className="font-display text-[clamp(2.2rem,5vw,4rem)] leading-[1.04] font-semibold tracking-[-0.04em] text-[#FFFFFF] m-0"
            />
          </div>

          <div className="lg:col-span-7">
            <div className="relative aspect-[4/3] w-full overflow-hidden rounded-[20px] bg-[#111310] border border-[#DDE3DA]/18">
              <img
                src="/images/atlas/basmati-2.jpg"
                alt="Illustrative optical scan of a Basmati rice grain"
                loading="lazy"
                className="w-full h-full object-cover opacity-90"
              />

              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-0 flex items-center justify-center"
              >
                <div className="w-56 h-56 sm:w-72 sm:h-72 rounded-full border border-[#DDE3DA]/28 flex items-center justify-center">
                  <div className="w-40 h-40 sm:w-48 sm:h-48 rounded-full border border-[#A3E635]/45" />
                </div>
              </div>

              <div
                data-scan-beam
                aria-hidden="true"
                className="pointer-events-none absolute inset-x-0 h-[2px]"
                style={{
                  top: '8%',
                  background: 'linear-gradient(90deg, transparent, #A3E635 50%, transparent)',
                  boxShadow: '0 0 18px 2px rgba(163, 230, 53, 0.6)',
                }}
              />

              <div className="absolute bottom-4 left-4 right-4 flex items-center justify-between text-[11.5px] font-mono-tech text-[#DDE3DA] bg-[#080C0A]/80 px-4 py-2 rounded-full border border-[#DDE3DA]/15">
                <span className="inline-flex items-center gap-1.5">
                  <ScanLine size={13} className="text-[#A3E635]" aria-hidden="true" />
                  <span>Illustrative visualization</span>
                </span>
                <span className="text-[#A3E635]">Live inference below</span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* 5. FUNCTIONAL SCANNER TRANSITION */}
      <section className="py-24 md:py-32 border-t border-[var(--border-subtle)] bg-[var(--bg-page)]">
        <div className="gv-container text-center max-w-2xl mx-auto space-y-8">
          <CinematicHeadline
            text="Point. Scan. Identify."
            as="h2"
            className="font-display text-[clamp(2.4rem,5.5vw,4.25rem)] leading-[1.02] font-semibold tracking-[-0.04em] m-0"
          />

          <div className="flex flex-wrap items-center justify-center gap-3.5">
            <Link
              to="/camera"
              className="gv-btn-primary rounded-full px-7 py-3.5 min-h-[48px] text-[14.5px]"
            >
              <Camera size={16} strokeWidth={1.85} aria-hidden="true" />
              <span>Live camera</span>
            </Link>
            <Link
              to="/inspect"
              className="gv-btn-secondary rounded-full px-7 py-3.5 min-h-[48px] text-[14.5px]"
            >
              <Upload size={16} strokeWidth={1.8} aria-hidden="true" />
              <span>Upload photo</span>
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
}
