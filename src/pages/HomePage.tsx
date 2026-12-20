import { Link } from 'react-router-dom';
import { motion } from 'motion/react';
import { Camera, Upload } from 'lucide-react';
import { GrainParticleField } from '@/components/GrainParticleField';
import { MaskedHeadline } from '@/components/EditorialReveal';
import { MOTION_EASE } from '@/utils/motion';

/**
 * Screen 02 — Opening Interface (Particle Universe).
 * Full-viewport Porcelain canvas with interactive rice-inspired particles.
 * Strictly includes only: RiceLens wordmark, Live camera, Upload photo,
 * Varieties navigation, and History navigation.
 */
export function HomePage() {
  return (
    <section className="relative flex-1 min-h-[calc(100vh-60px)] flex items-center justify-center overflow-hidden">
      <GrainParticleField variant="hero" />

      <div className="gv-container relative z-10 py-12 flex flex-col items-center text-center">
        <MaskedHeadline
          text="RiceLens"
          as="h1"
          delay={0.05}
          className="font-display text-[clamp(3.25rem,8.5vw,6.75rem)] leading-[0.98] font-semibold tracking-[-0.045em] m-0"
        />

        <motion.div
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.25, duration: 0.55, ease: MOTION_EASE.editorial }}
          className="mt-10 flex flex-wrap items-center justify-center gap-3.5"
        >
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
        </motion.div>

        <motion.nav
          aria-label="Secondary destinations"
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.4, duration: 0.55, ease: MOTION_EASE.editorial }}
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
        </motion.nav>
      </div>
    </section>
  );
}
