import { useEffect, useRef } from 'react';
import { useTheme } from '@/app/ThemeContext';

/**
 * Lightweight animated paddy-field stalk silhouette rendered at the bottom
 * of Chapter 1 ("It begins with a grain."). Automatically pauses when
 * off-screen or when prefers-reduced-motion is enabled.
 */
export function PaddyHorizonCanvas() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const { theme } = useTheme();

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) return;

    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    let rafId = 0;
    let inView = true;

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = canvas.clientWidth || window.innerWidth;
      const h = canvas.clientHeight || 160;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    resize();

    const stalkCount = window.innerWidth < 640 ? 28 : 56;
    const stalks = Array.from({ length: stalkCount }, (_, i) => ({
      xFrac: (i + 0.5) / stalkCount + ((i % 3) - 1) * 0.008,
      heightFrac: 0.42 + ((i * 37) % 100) / 220,
      phase: i * 0.45,
      lean: ((i % 5) - 2) * 0.06,
    }));

    const draw = (t: number) => {
      const w = canvas.clientWidth || window.innerWidth;
      const h = canvas.clientHeight || 160;
      ctx.clearRect(0, 0, w, h);

      const stalkStroke =
        theme === 'dark' ? 'rgba(169, 182, 154, 0.24)' : 'rgba(25, 60, 48, 0.16)';
      const grainFill =
        theme === 'dark' ? 'rgba(196, 165, 116, 0.42)' : 'rgba(196, 165, 116, 0.52)';

      for (const s of stalks) {
        const baseX = s.xFrac * w;
        const baseY = h;
        const sway = reduced ? 0 : Math.sin(t * 0.0011 + s.phase) * 9;
        const tipX = baseX + sway + s.lean * 60;
        const tipY = h * (1 - s.heightFrac);

        ctx.beginPath();
        ctx.moveTo(baseX, baseY);
        ctx.quadraticCurveTo(baseX + sway * 0.4, (baseY + tipY) * 0.5, tipX, tipY);
        ctx.strokeStyle = stalkStroke;
        ctx.lineWidth = 1.15;
        ctx.stroke();

        // Drooping panicle grains at tip
        for (let g = 0; g < 3; g++) {
          const gx = tipX + (g - 1) * 3.5 + sway * 0.12;
          const gy = tipY + g * 4.5;
          ctx.save();
          ctx.translate(gx, gy);
          ctx.rotate(0.45 + sway * 0.015);
          ctx.beginPath();
          ctx.ellipse(0, 0, 3.2, 1.35, 0, 0, Math.PI * 2);
          ctx.fillStyle = grainFill;
          ctx.fill();
          ctx.restore();
        }
      }

      if (!reduced && inView) {
        rafId = requestAnimationFrame(draw);
      }
    };

    const io = new IntersectionObserver(
      ([entry]) => {
        inView = entry?.isIntersecting ?? true;
        if (inView && !reduced && !rafId) {
          rafId = requestAnimationFrame(draw);
        } else if (!inView && rafId) {
          cancelAnimationFrame(rafId);
          rafId = 0;
        }
      },
      { threshold: 0.05 },
    );
    io.observe(canvas);

    window.addEventListener('resize', resize, { passive: true });
    rafId = requestAnimationFrame(draw);

    return () => {
      io.disconnect();
      window.removeEventListener('resize', resize);
      if (rafId) cancelAnimationFrame(rafId);
    };
  }, [theme]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="pointer-events-none absolute inset-x-0 bottom-0 w-full h-36 sm:h-44"
    />
  );
}
