import { useEffect, useRef } from 'react';
import { useTheme } from '@/app/ThemeContext';

type ParticleVariant = 'hero' | 'dark-card' | 'rings';

interface GrainParticle {
  angle: number;
  baseRadius: number;
  radius: number;
  x: number;
  y: number;
  vx: number;
  vy: number;
  length: number;
  width: number;
  alpha: number;
  phase: number;
  speed: number;
  colorIdx: number;
  ringIdx?: number;
}

interface GrainParticleFieldProps {
  variant?: ParticleVariant;
  className?: string;
  /** Optional external hover activation intensity (0..1) */
  activeBoost?: number;
  /** Pause animation loop during computationally intensive inference */
  paused?: boolean;
}

const LIGHT_PALETTE = [
  [25, 60, 48], // Deep Forest #193C30
  [169, 182, 154], // Muted Sage #A9B69A
  [196, 165, 116], // Champagne #C4A574
  [17, 19, 16], // Obsidian #111310
];

const DARK_PALETTE = [
  [232, 223, 200], // Grain Ivory #E8DFC8
  [169, 182, 154], // Muted Sage #A9B69A
  [196, 165, 116], // Champagne #C4A574
  [250, 250, 247], // Porcelain #FAFAF7
];

function drawRiceGrain(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  length: number,
  width: number,
  angle: number,
  fill: string,
) {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(angle);
  ctx.fillStyle = fill;
  ctx.beginPath();
  // Tapered organic rice-kernel silhouette (pointed ends, gentle belly)
  const hl = length * 0.5;
  const hw = width * 0.5;
  ctx.moveTo(-hl, 0);
  ctx.bezierCurveTo(-hl * 0.45, -hw * 1.15, hl * 0.45, -hw * 1.15, hl, 0);
  ctx.bezierCurveTo(hl * 0.45, hw * 1.15, -hl * 0.45, hw * 1.15, -hl, 0);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

export function GrainParticleField({
  variant = 'hero',
  className = '',
  activeBoost = 0,
  paused = false,
}: GrainParticleFieldProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const boostRef = useRef(activeBoost);
  const pausedRef = useRef(paused);
  const { theme } = useTheme();

  useEffect(() => {
    boostRef.current = activeBoost;
  }, [activeBoost]);

  useEffect(() => {
    pausedRef.current = paused;
  }, [paused]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

    let width = 0;
    let height = 0;
    let dpr = 1;
    let particles: GrainParticle[] = [];
    let rafId: number | null = null;
    let isVisible = true;
    let lastTime = performance.now();

    // Smoothly damped cursor halo center (normalized -> pixels)
    const pointer = { x: 0, y: 0, active: false };
    const halo = { x: 0, y: 0 };

    // Ring centers for `rings` variant (inspired by multi-ring orbital cluster)
    const ringCenters = [
      { rx: 0.22, ry: 0.34 },
      { rx: 0.54, ry: 0.22 },
      { rx: 0.80, ry: 0.38 },
      { rx: 0.30, ry: 0.72 },
      { rx: 0.68, ry: 0.74 },
    ];

    const getPalette = () => (variant === 'dark-card' || theme === 'dark' ? DARK_PALETTE : LIGHT_PALETTE);

    function seedParticles() {
      const minDim = Math.min(width, height);
      const isNarrow = width < 768;
      particles = [];

      if (variant === 'rings') {
        const countPerRing = isNarrow ? 26 : 44;
        ringCenters.forEach((rc, rIdx) => {
          const ringR = minDim * (0.17 + (rIdx % 2) * 0.045);
          for (let i = 0; i < countPerRing; i++) {
            const angle = (i / countPerRing) * Math.PI * 2 + Math.random() * 0.14;
            const rJitter = ringR + (Math.random() - 0.5) * minDim * 0.06;
            const cx = width * rc.rx;
            const cy = height * rc.ry;
            particles.push({
              angle,
              baseRadius: rJitter,
              radius: rJitter,
              x: cx + Math.cos(angle) * rJitter,
              y: cy + Math.sin(angle) * rJitter,
              vx: 0,
              vy: 0,
              length: 4 + Math.random() * 3.5,
              width: 1.5 + Math.random() * 1.1,
              alpha: 0.16 + Math.random() * 0.28,
              phase: Math.random() * Math.PI * 2,
              speed: (0.04 + Math.random() * 0.05) * (rIdx % 2 === 0 ? 1 : -1),
              colorIdx: rIdx % 3 === 0 ? 2 : 0,
              ringIdx: rIdx,
            });
          }
        });
        // Subtle sparse ambient grains
        const dust = isNarrow ? 28 : 56;
        for (let i = 0; i < dust; i++) {
          particles.push({
            angle: Math.random() * Math.PI * 2,
            baseRadius: 0,
            radius: 0,
            x: Math.random() * width,
            y: Math.random() * height,
            vx: (Math.random() - 0.5) * 0.08,
            vy: (Math.random() - 0.5) * 0.08,
            length: 2.8 + Math.random() * 2.2,
            width: 1.1 + Math.random() * 0.8,
            alpha: 0.1 + Math.random() * 0.16,
            phase: Math.random() * Math.PI * 2,
            speed: 0.2 + Math.random() * 0.3,
            colorIdx: 3,
          });
        }
        return;
      }

      // Hero & Dark-card radial orbital rice-grain field
      const total =
        variant === 'hero'
          ? isNarrow
            ? 90
            : 230
          : isNarrow
            ? 70
            : 155;

      const maxR = Math.hypot(width * 0.56, height * 0.6);
      const minR =
        variant === 'hero'
          ? isNarrow
            ? minDim * 0.44
            : minDim * 0.30
          : minDim * 0.24;

      for (let i = 0; i < total; i++) {
        const angle = (i / total) * Math.PI * 2 + (Math.random() - 0.5) * 0.22;
        // Bias density toward an orbital band leaving a tranquil legible center
        const t = Math.pow(Math.random(), 0.72);
        const baseRadius = minR + t * (maxR - minR);
        const cx = width * 0.5;
        const cy = height * 0.5;
        particles.push({
          angle,
          baseRadius,
          radius: baseRadius,
          x: cx + Math.cos(angle) * baseRadius,
          y: cy + Math.sin(angle) * baseRadius,
          vx: 0,
          vy: 0,
          length: variant === 'hero' ? 6.5 + Math.random() * 8.5 : 5.5 + Math.random() * 7.5,
          width: variant === 'hero' ? 2.1 + Math.random() * 2.0 : 1.8 + Math.random() * 1.6,
          alpha: (variant === 'dark-card' ? 0.26 : 0.18) + (1 - Math.abs(t - 0.45)) * 0.38,
          phase: Math.random() * Math.PI * 2,
          speed: (0.018 + Math.random() * 0.028) * (i % 5 === 0 ? -1 : 1),
          colorIdx: i % 4 === 0 ? 2 : i % 3 === 0 ? 1 : 0,
        });
      }
    }

    function resize() {
      if (!canvas) return;
      const rect = canvas.parentElement?.getBoundingClientRect();
      if (!rect || rect.width === 0 || rect.height === 0) return;
      width = rect.width;
      height = rect.height;
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      ctx!.setTransform(dpr, 0, 0, dpr, 0, 0);
      if (!pointer.active) {
        halo.x = width * 0.5;
        halo.y = height * 0.5;
      }
      seedParticles();
      renderFrame(performance.now(), 0);
    }

    function renderFrame(now: number, dt: number) {
      if (!ctx) return;
      ctx.clearRect(0, 0, width, height);

      const palette = getPalette();
      const targetX = pointer.active ? pointer.x : width * 0.5 + Math.sin(now * 0.00028) * 32;
      const targetY = pointer.active ? pointer.y : height * 0.48 + Math.cos(now * 0.00022) * 20;

      // Critically damped halo interpolation
      const lerpFactor = prefersReduced ? 1 : 1 - Math.exp(-3.4 * Math.min(dt, 0.05));
      halo.x += (targetX - halo.x) * lerpFactor;
      halo.y += (targetY - halo.y) * lerpFactor;

      const boost = boostRef.current;

      for (let i = 0; i < particles.length; i++) {
        const p = particles[i];
        const rgb = palette[p.colorIdx] || palette[0];

        if (variant === 'rings') {
          let tx: number;
          let ty: number;
          let drawAngle: number;
          let alpha = p.alpha * (0.45 + boost * 0.9);

          if (p.ringIdx !== undefined) {
            const rc = ringCenters[p.ringIdx];
            const cx = width * rc.rx;
            const cy = height * rc.ry;
            if (!prefersReduced) {
              p.angle += p.speed * dt * (0.65 + boost * 1.1);
            }
            const breathe = prefersReduced ? 0 : Math.sin(now * 0.001 + p.phase) * 5;
            tx = cx + Math.cos(p.angle) * (p.baseRadius + breathe);
            ty = cy + Math.sin(p.angle) * (p.baseRadius + breathe);
            drawAngle = p.angle + Math.PI * 0.5;
          } else {
            if (!prefersReduced) {
              p.x += p.vx;
              p.y += p.vy;
              if (p.x < 0) p.x += width;
              if (p.x > width) p.x -= width;
              if (p.y < 0) p.y += height;
              if (p.y > height) p.y -= height;
            }
            tx = p.x;
            ty = p.y;
            drawAngle = p.angle;
          }

          // Gentle pointer repulsion inside rings variant
          if (pointer.active && !prefersReduced) {
            const dx = tx - halo.x;
            const dy = ty - halo.y;
            const dist = Math.hypot(dx, dy);
            const repulseR = 115;
            if (dist < repulseR && dist > 0.1) {
              const push = (1 - dist / repulseR) * 24;
              tx += (dx / dist) * push;
              ty += (dy / dist) * push;
              alpha = Math.min(0.82, alpha + (1 - dist / repulseR) * 0.25);
            }
          }

          const s = 1 - Math.exp(-7 * Math.min(dt, 0.05));
          if (!prefersReduced && p.ringIdx !== undefined) {
            p.x += (tx - p.x) * s;
            p.y += (ty - p.y) * s;
          }
          drawRiceGrain(
            ctx,
            p.ringIdx !== undefined ? p.x : tx,
            p.ringIdx !== undefined ? p.y : ty,
            p.length,
            p.width,
            drawAngle,
            `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${alpha.toFixed(3)})`,
          );
          continue;
        }

        // Hero & Dark-card orbital rice-grain physics
        if (!prefersReduced) {
          p.angle += p.speed * dt;
        }
        const wave = prefersReduced ? 0 : Math.sin(now * 0.0009 + p.phase) * 14;
        const targetR = p.baseRadius + wave;
        const anchorX = width * 0.5 + Math.cos(p.angle) * targetR;
        const anchorY = height * 0.5 + Math.sin(p.angle) * targetR;

        // Subtle shift toward damped halo center (Antigravity orbital drift)
        const offsetX = (halo.x - width * 0.5) * 0.16;
        const offsetY = (halo.y - height * 0.5) * 0.16;
        const goalX = anchorX + offsetX;
        const goalY = anchorY + offsetY;

        if (!prefersReduced) {
          // Spring attraction toward orbital anchor
          p.vx += (goalX - p.x) * 0.025;
          p.vy += (goalY - p.y) * 0.025;

          // Cursor magnetic repulsion creating a clear serene pocket around the pointer
          if (pointer.active) {
            const dx = p.x - pointer.x;
            const dy = p.y - pointer.y;
            const dist = Math.hypot(dx, dy);
            const repulseRadius = 155;
            if (dist < repulseRadius && dist > 1) {
              const force = ((repulseRadius - dist) / repulseRadius) * 1.45;
              p.vx += (dx / dist) * force;
              p.vy += (dy / dist) * force;
            }
          }

          // Smooth velocity damping
          p.vx *= 0.86;
          p.vy *= 0.86;
          p.x += p.vx;
          p.y += p.vy;
        } else {
          p.x = anchorX;
          p.y = anchorY;
        }

        // Orient kernel along radial orbital direction with serene elliptical text-safe void
        const radialAngle = Math.atan2(p.y - halo.y, p.x - halo.x);
        const rxSafe = variant === 'hero' ? Math.max(210, width * (width < 768 ? 0.52 : 0.30)) : width * 0.22;
        const rySafe = variant === 'hero' ? Math.max(220, height * (width < 768 ? 0.44 : 0.32)) : height * 0.24;
        const normEllipse = Math.hypot((p.x - width * 0.5) / rxSafe, (p.y - height * 0.5) / rySafe);
        const centerFade = Math.min(1, Math.max(0, (normEllipse - 0.78) / 0.45));
        const proximityGlow = pointer.active
          ? Math.max(0, 1 - Math.hypot(p.x - pointer.x, p.y - pointer.y) / 220) * 0.3
          : 0;
        const alpha = Math.min(0.86, (p.alpha + proximityGlow) * centerFade);

        if (alpha > 0.02) {
          drawRiceGrain(
            ctx,
            p.x,
            p.y,
            p.length,
            p.width,
            radialAngle,
            `rgba(${rgb[0]},${rgb[1]},${rgb[2]},${alpha.toFixed(3)})`,
          );
        }
      }
    }

    function tick(now: number) {
      const dt = Math.min(0.05, Math.max(0.001, (now - lastTime) / 1000));
      lastTime = now;
      if (isVisible && !document.hidden && !pausedRef.current) {
        renderFrame(now, dt);
      }
      if (!prefersReduced) {
        rafId = requestAnimationFrame(tick);
      }
    }

    const host = canvas.parentElement;
    const onPointerMove = (e: PointerEvent) => {
      if (!host) return;
      const rect = host.getBoundingClientRect();
      pointer.x = e.clientX - rect.left;
      pointer.y = e.clientY - rect.top;
      pointer.active = true;
    };
    const onPointerLeave = () => {
      pointer.active = false;
    };
    const onTouchMove = (e: TouchEvent) => {
      if (!host || !e.touches[0]) return;
      const rect = host.getBoundingClientRect();
      pointer.x = e.touches[0].clientX - rect.left;
      pointer.y = e.touches[0].clientY - rect.top;
      pointer.active = true;
    };

    const observer = new IntersectionObserver(
      (entries) => {
        isVisible = entries[0]?.isIntersecting ?? true;
      },
      { threshold: 0.01 },
    );
    if (host) {
      observer.observe(host);
      host.addEventListener('pointermove', onPointerMove, { passive: true });
      host.addEventListener('pointerleave', onPointerLeave);
      host.addEventListener('touchmove', onTouchMove, { passive: true });
      host.addEventListener('touchend', onPointerLeave);
    }

    const resizeObserver = new ResizeObserver(() => resize());
    if (host) resizeObserver.observe(host);

    resize();
    if (!prefersReduced) {
      lastTime = performance.now();
      rafId = requestAnimationFrame(tick);
    }

    return () => {
      if (rafId !== null) cancelAnimationFrame(rafId);
      observer.disconnect();
      resizeObserver.disconnect();
      if (host) {
        host.removeEventListener('pointermove', onPointerMove);
        host.removeEventListener('pointerleave', onPointerLeave);
        host.removeEventListener('touchmove', onTouchMove);
        host.removeEventListener('touchend', onPointerLeave);
      }
    };
  }, [variant, theme]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className={`pointer-events-none block absolute inset-0 ${className}`}
    />
  );
}
