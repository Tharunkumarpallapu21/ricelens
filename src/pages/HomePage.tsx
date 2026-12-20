import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import gsap from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { ArrowRight, Camera, ScanLine, Upload } from 'lucide-react';
import { GrainParticleField } from '@/components/GrainParticleField';
import { MaskedHeadline } from '@/components/EditorialReveal';
import { PaddyHorizonCanvas } from '@/components/ScrollStoryCanvas';

gsap.registerPlugin(ScrollTrigger);

interface FlagshipVariety {
  id: string;
  name: string;
  origin: string;
  morphology: string;
  image: string;
}

const FLAGSHIP_VARIETIES: FlagshipVariety[] = [
  {
    id: 'arborio',
    name: 'Arborio',
    origin: 'Po Valley, Italy',
    morphology: 'Short, broad kernel with a distinct opaque white chalky core.',
    image: '/images/atlas/arborio-1.jpg',
  },
  {
    id: 'basmati',
    name: 'Basmati',
    origin: 'Indo-Gangetic Plains',
    morphology: 'Extra-long slender grain with high length-to-width ratio and tapered tip.',
    image: '/images/atlas/basmati-1.jpg',
  },
  {
    id: 'ipsala',
    name: 'Ipsala',
    origin: 'Thrace Region, Turkey',
    morphology: 'Medium-bold translucent kernel with uniform rounded shoulders.',
    image: '/images/atlas/ipsala-1.jpg',
  },
  {
    id: 'jasmine',
    name: 'Jasmine',
    origin: 'Thailand / Southeast Asia',
    morphology: 'Long, semi-translucent slender grain with gentle dorsal curvature.',
    image: '/images/atlas/jasmine-1.jpg',
  },
  {
    id: 'karacadag',
    name: 'Karacadag',
    origin: 'Southeastern Anatolia',
    morphology: 'Compact, slightly amber-tinted highland grain with firm surface texture.',
    image: '/images/atlas/karacadag-1.jpg',
  },
];

/**
 * Antigravity-inspired 5-chapter visual storytelling homepage.
 * Keeps Live camera & Upload photo immediately accessible above the fold
 * with full reduced-motion support and zero fabricated metrics.
 */
export function HomePage() {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const [activeVarietyIdx, setActiveVarietyIdx] = useState(1); // Basmati default
  const activeVariety = FLAGSHIP_VARIETIES[activeVarietyIdx];

  useEffect(() => {
    const root = rootRef.current;
    if (!root) return;

    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    if (reduced) return;

    const ctx = gsap.context(() => {
      gsap.utils.toArray<HTMLElement>('[data-story-reveal]').forEach((el) => {
        gsap.fromTo(
          el,
          { y: 28, opacity: 0 },
          {
            y: 0,
            opacity: 1,
            duration: 0.85,
            ease: 'power3.out',
            scrollTrigger: {
              trigger: el,
              start: 'top 82%',
              once: true,
            },
          },
        );
      });

      const plate = root.querySelector<HTMLElement>('[data-macro-plate]');
      if (plate) {
        gsap.fromTo(
          plate,
          { scale: 1.08, clipPath: 'inset(8% 4% 8% 4% round 20px)' },
          {
            scale: 1,
            clipPath: 'inset(0% 0% 0% 0% round 20px)',
            ease: 'none',
            scrollTrigger: {
              trigger: plate,
              start: 'top 85%',
              end: 'bottom 45%',
              scrub: 0.6,
            },
          },
        );
      }

      const scanBeam = root.querySelector<HTMLElement>('[data-cv-scan-beam]');
      if (scanBeam) {
        gsap.fromTo(
          scanBeam,
          { yPercent: 0 },
          {
            yPercent: 92,
            ease: 'none',
            scrollTrigger: {
              trigger: '[data-cv-stage]',
              start: 'top 75%',
              end: 'bottom 35%',
              scrub: 0.5,
            },
          },
        );
      }
    }, root);

    return () => ctx.revert();
  }, []);

  return (
    <div ref={rootRef} className="overflow-x-clip">
      {/* CHAPTER 1 — Cinematic Paddy-Field Introduction */}
      <section className="relative min-h-[calc(100vh-60px)] flex items-center justify-center overflow-hidden">
        <GrainParticleField variant="hero" />
        <PaddyHorizonCanvas />

        <div className="gv-container relative z-10 py-14 flex flex-col items-center text-center">
          <p className="font-mono-tech text-[11.5px] uppercase tracking-[0.18em] text-[var(--text-muted)] m-0 mb-4">
            It begins with a grain.
          </p>

          <MaskedHeadline
            text="RiceLens"
            as="h1"
            delay={0.05}
            className="font-display text-[clamp(3.25rem,8.5vw,6.75rem)] leading-[0.98] font-semibold tracking-[-0.045em] m-0"
          />

          <div className="mt-10 flex flex-wrap items-center justify-center gap-3.5">
            <Link
              to="/camera"
              className="gv-btn-primary rounded-full px-7 py-3.5 min-h-[48px] text-[14.5px]"
            >
              <Camera size={16} strokeWidth={1.85} aria-hidden="true" />
              <span>Live camera</span>
            </Link>
            <Link
              to="/inspect"
              className="gv-btn-secondary rounded-full px-7 py-3.5 min-h-[48px] text-[14.5px] bg-[var(--bg-surface)]/88 backdrop-blur-sm"
            >
              <Upload size={16} strokeWidth={1.8} aria-hidden="true" />
              <span>Upload photo</span>
            </Link>
          </div>

          <nav
            aria-label="Secondary destinations"
            className="mt-8 flex items-center gap-7 text-[14px] font-medium"
          >
            <Link
              to="/varieties"
              className="text-[var(--text-secondary)] hover:text-[var(--text-primary)] no-underline transition-colors"
            >
              Varieties
            </Link>
            <span className="w-1 h-1 rounded-full bg-[var(--border-default)]" aria-hidden="true" />
            <Link
              to="/history"
              className="text-[var(--text-secondary)] hover:text-[var(--text-primary)] no-underline transition-colors"
            >
              History
            </Link>
          </nav>
        </div>
      </section>

      {/* CHAPTER 2 — Macro Rice Grain Transformation */}
      <section className="py-20 md:py-28 border-t border-[var(--border-subtle)]">
        <div className="gv-container grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-14 items-center">
          <div data-story-reveal className="lg:col-span-5 space-y-4">
            <span className="gv-eyebrow block">02 · Macro Morphology</span>
            <h2 className="font-display text-[clamp(2rem,4vw,3.1rem)] font-semibold leading-[1.06] tracking-[-0.035em] m-0">
              Similar at first sight. Different by nature.
            </h2>
            <p className="text-[15.5px] leading-relaxed text-[var(--text-secondary)] m-0">
              Length-to-width proportions, chalky endosperm cores, and surface translucency
              separate cultivars that look identical to the unaided eye.
            </p>
          </div>

          <div className="lg:col-span-7">
            <div
              data-macro-plate
              className="relative aspect-[16/10] w-full overflow-hidden rounded-[20px] bg-[#080C0A] border border-[var(--border-subtle)] shadow-[var(--shadow-sm)]"
            >
              <img
                src="/images/hero-specimen-plate.jpg"
                alt="Macro studio plate of rice grain specimens"
                loading="lazy"
                className="w-full h-full object-cover"
              />
            </div>
          </div>
        </div>
      </section>

      {/* CHAPTER 3 — Computer Vision Scanning Animation */}
      <section
        data-cv-stage
        className="py-20 md:py-28 border-t border-[var(--border-subtle)] bg-[var(--bg-surface-subtle)]"
      >
        <div className="gv-container grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-14 items-center">
          <div className="lg:col-span-6 order-2 lg:order-1">
            <div className="relative aspect-[4/3] w-full max-w-xl mx-auto overflow-hidden rounded-[20px] bg-[#080C0A] border border-[#DDE3DA]/15">
              <img
                src="/images/atlas/basmati-1.jpg"
                alt="High-contrast optical scan view of a Basmati grain"
                loading="lazy"
                className="w-full h-full object-cover opacity-90"
              />

              {/* Optical reticle & scroll-scrubbed scan beam */}
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-0 flex items-center justify-center"
              >
                <div className="w-52 h-52 sm:w-64 sm:h-64 rounded-full border border-[#DDE3DA]/30 flex items-center justify-center">
                  <div className="w-36 h-36 sm:w-44 sm:h-44 rounded-full border border-[#A3E635]/40" />
                </div>
              </div>

              <div
                data-cv-scan-beam
                aria-hidden="true"
                className="pointer-events-none absolute inset-x-0 top-0 h-[2px]"
                style={{
                  background: 'linear-gradient(90deg, transparent, #A3E635 50%, transparent)',
                  boxShadow: '0 0 18px 2px rgba(163, 230, 53, 0.55)',
                }}
              />

              <div className="absolute bottom-4 left-4 right-4 flex items-center justify-between text-[11.5px] font-mono-tech text-[#DDE3DA] bg-[#080C0A]/75 backdrop-blur-sm px-3.5 py-2 rounded-full border border-[#DDE3DA]/15">
                <span className="inline-flex items-center gap-1.5">
                  <ScanLine size={13} className="text-[#A3E635]" aria-hidden="true" />
                  <span>Stage 1 Detector → Stage 2 CNN</span>
                </span>
                <span className="text-[#A3E635]">96×96 WebGL</span>
              </div>
            </div>
          </div>

          <div data-story-reveal className="lg:col-span-6 order-1 lg:order-2 space-y-5">
            <span className="gv-eyebrow block">03 · Optical Inference</span>
            <h2 className="font-display text-[clamp(2rem,4vw,3.1rem)] font-semibold leading-[1.06] tracking-[-0.035em] m-0">
              See beyond the surface.
            </h2>
            <p className="text-[15.5px] leading-relaxed text-[var(--text-secondary)] m-0">
              A dedicated rice-presence detector filters non-grain objects before a calibrated
              convolutional network and open-set similarity gate evaluate cultivar identity directly
              on your device.
            </p>
          </div>
        </div>
      </section>

      {/* CHAPTER 4 — Interactive Presentation of the Five Flagship Varieties */}
      <section className="py-20 md:py-28 border-t border-[var(--border-subtle)]">
        <div className="gv-container space-y-10">
          <div data-story-reveal className="flex flex-wrap items-end justify-between gap-4">
            <div className="space-y-2.5 max-w-xl">
              <span className="gv-eyebrow block">04 · Reference Cultivars</span>
              <h2 className="font-display text-[clamp(2rem,4vw,3.1rem)] font-semibold leading-[1.06] tracking-[-0.035em] m-0">
                Five varieties. Distinct identities.
              </h2>
            </div>
            <Link
              to="/varieties"
              className="inline-flex items-center gap-1.5 text-[14px] font-medium text-[var(--text-accent)] hover:underline no-underline"
            >
              <span>Explore all 87 validated varieties</span>
              <ArrowRight size={14} aria-hidden="true" />
            </Link>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
            <div className="lg:col-span-5 flex flex-col gap-2" role="tablist" aria-label="Five flagship rice varieties">
              {FLAGSHIP_VARIETIES.map((v, idx) => {
                const selected = idx === activeVarietyIdx;
                return (
                  <button
                    key={v.id}
                    type="button"
                    role="tab"
                    aria-selected={selected}
                    onClick={() => setActiveVarietyIdx(idx)}
                    className={[
                      'w-full text-left px-5 py-4 rounded-[14px] border transition-colors cursor-pointer',
                      selected
                        ? 'bg-[var(--bg-surface)] border-[var(--border-strong)] shadow-[var(--shadow-xs)]'
                        : 'bg-transparent border-[var(--border-subtle)] hover:border-[var(--border-default)]',
                    ].join(' ')}
                  >
                    <div className="flex items-baseline justify-between gap-3">
                      <span className="font-display text-[19px] font-semibold text-[var(--text-primary)]">
                        {v.name}
                      </span>
                      <span className="font-mono-tech text-[11.5px] text-[var(--text-muted)]">
                        {v.origin}
                      </span>
                    </div>
                    {selected && (
                      <p className="text-[13.5px] text-[var(--text-secondary)] m-0 mt-1.5 leading-relaxed">
                        {v.morphology}
                      </p>
                    )}
                  </button>
                );
              })}
            </div>

            <div className="lg:col-span-7">
              <div className="relative aspect-[16/11] w-full overflow-hidden rounded-[20px] bg-[#080C0A] border border-[var(--border-subtle)]">
                <img
                  key={activeVariety.id}
                  src={activeVariety.image}
                  alt={`${activeVariety.name} macro grain specimen`}
                  className="w-full h-full object-cover transition-opacity duration-300"
                />
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* CHAPTER 5 — Functional Scanner Introduction */}
      <section className="py-20 md:py-28 border-t border-[var(--border-subtle)] bg-[var(--bg-surface-subtle)]">
        <div data-story-reveal className="gv-container text-center max-w-2xl mx-auto space-y-6">
          <span className="gv-eyebrow block">05 · Ready On Device</span>
          <h2 className="font-display text-[clamp(2.25rem,5vw,3.75rem)] font-semibold leading-[1.02] tracking-[-0.04em] m-0">
            Point. Scan. Identify.
          </h2>
          <div className="flex flex-wrap items-center justify-center gap-3.5 pt-2">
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
