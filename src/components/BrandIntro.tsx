import { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { MOTION_EASE } from '@/utils/motion';

const SESSION_KEY = 'ricelens-intro-seen';

interface ConstellationParticle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  tx: number;
  ty: number;
  angle: number;
  targetAngle: number;
  length: number;
  width: number;
  color: string;
}

/**
 * Screen 01 — Grain Constellation.
 * Rice-shaped particles emerge, rotate, float, and assemble into the
 * actual letterforms of the RiceLens wordmark before dissolving cleanly.
 */
export function BrandIntro() {
  const [visible, setVisible] = useState<boolean>(() => {
    if (typeof window === 'undefined') return false;
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return false;
    try {
      return window.sessionStorage.getItem(SESSION_KEY) !== '1';
    } catch {
      return false;
    }
  });
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const dismiss = () => {
    try {
      window.sessionStorage.setItem(SESSION_KEY, '1');
    } catch {
      // ignore storage errors
    }
    setVisible(false);
  };

  useEffect(() => {
    if (!visible) return;

    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) {
      dismiss();
      return;
    }

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = window.innerWidth;
    const height = window.innerHeight;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Sample target coordinates from "RiceLens" letterforms on an offscreen canvas
    const off = document.createElement('canvas');
    const offW = Math.min(720, Math.round(width * 0.86));
    const offH = 160;
    off.width = offW;
    off.height = offH;
    const offCtx = off.getContext('2d');
    const targets: Array<{ x: number; y: number }> = [];

    if (offCtx) {
      const fontSize = Math.max(46, Math.min(104, Math.round(offW * 0.175)));
      offCtx.fillStyle = '#000000';
      offCtx.font = `700 ${fontSize}px "Space Grotesk", "Manrope", sans-serif`;
      offCtx.textAlign = 'center';
      offCtx.textBaseline = 'middle';
      offCtx.fillText('RiceLens', offW / 2, offH / 2);

      const img = offCtx.getImageData(0, 0, offW, offH).data;
      const step = width < 640 ? 5 : 6;
      const originX = (width - offW) * 0.5;
      const originY = (height - offH) * 0.48;
      for (let py = 0; py < offH; py += step) {
        for (let px = 0; px < offW; px += step) {
          if (img[(py * offW + px) * 4 + 3] > 128) {
            targets.push({ x: originX + px, y: originY + py });
          }
        }
      }
    }

    // Cap particles for silky 60fps
    const maxCount = width < 640 ? 190 : 310;
    const sampled =
      targets.length > maxCount
        ? targets.filter((_, idx) => idx % Math.ceil(targets.length / maxCount) === 0)
        : targets;

    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    const palette = isDark
      ? ['#E8DFC8', '#A9B69A', '#C4A574', '#FAFAF7']
      : ['#111310', '#193C30', '#C4A574', '#6E8261'];

    const cx = width * 0.5;
    const cy = height * 0.48;
    const particles: ConstellationParticle[] = sampled.map((pt, i) => {
      const theta = Math.random() * Math.PI * 2;
      const dist = Math.max(width, height) * (0.22 + Math.random() * 0.36);
      return {
        x: cx + Math.cos(theta) * dist,
        y: cy + Math.sin(theta) * dist,
        vx: (Math.random() - 0.5) * 4,
        vy: (Math.random() - 0.5) * 4,
        tx: pt.x,
        ty: pt.y,
        angle: theta,
        targetAngle: (Math.random() - 0.5) * 0.65,
        length: width < 640 ? 5.5 : 7,
        width: width < 640 ? 2.2 : 2.7,
        color: palette[i % palette.length],
      };
    });

    const start = performance.now();
    const totalMs = 1480;
    let rafId = 0;

    const render = (now: number) => {
      const elapsed = now - start;
      const p = Math.min(1, elapsed / totalMs);
      ctx.clearRect(0, 0, width, height);

      const releasing = p > 0.78;
      const releaseAlpha = releasing ? Math.max(0, 1 - (p - 0.78) / 0.22) : 1;

      for (let i = 0; i < particles.length; i++) {
        const pt = particles[i];
        if (!releasing) {
          // Spring attraction with organic inertia toward RiceLens letterforms
          pt.vx += (pt.tx - pt.x) * 0.085;
          pt.vy += (pt.ty - pt.y) * 0.085;
          pt.vx *= 0.78;
          pt.vy *= 0.78;
        } else {
          // Gentle outward dispersion into the opening particle universe
          const dx = pt.x - cx;
          const dy = pt.y - cy;
          const d = Math.max(1, Math.hypot(dx, dy));
          pt.vx += (dx / d) * 0.9;
          pt.vy += (dy / d) * 0.9;
        }
        pt.x += pt.vx;
        pt.y += pt.vy;
        pt.angle += (pt.targetAngle - pt.angle) * 0.1;

        ctx.save();
        ctx.translate(pt.x, pt.y);
        ctx.rotate(pt.angle);
        ctx.globalAlpha = Math.min(1, p * 3.5) * releaseAlpha;
        ctx.fillStyle = pt.color;
        ctx.beginPath();
        const hl = pt.length * 0.5;
        const hw = pt.width * 0.5;
        ctx.moveTo(-hl, 0);
        ctx.bezierCurveTo(-hl * 0.45, -hw * 1.15, hl * 0.45, -hw * 1.15, hl, 0);
        ctx.bezierCurveTo(hl * 0.45, hw * 1.15, -hl * 0.45, hw * 1.15, -hl, 0);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }

      if (elapsed < totalMs) {
        rafId = requestAnimationFrame(render);
      } else {
        dismiss();
      }
    };

    rafId = requestAnimationFrame(render);

    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' || e.key === 'Enter' || e.key === ' ') dismiss();
    };
    window.addEventListener('keydown', onKey);

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener('keydown', onKey);
    };
  }, [visible]);

  return (
    <AnimatePresence>
      {visible && (
        <motion.div
          role="presentation"
          initial={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.4, ease: MOTION_EASE.editorial }}
          onClick={dismiss}
          className="fixed inset-0 z-[100] cursor-pointer"
          style={{ backgroundColor: 'var(--bg-page)' }}
          aria-label="Skip RiceLens introduction"
        >
          <canvas ref={canvasRef} className="absolute inset-0 pointer-events-none" aria-hidden="true" />
        </motion.div>
      )}
    </AnimatePresence>
  );
}
