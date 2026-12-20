import { useEffect, useRef } from 'react';

/**
 * Subtle desktop-only optical reticle cursor follower.
 * Automatically disabled on touch devices (pointer: coarse) and under prefers-reduced-motion.
 */
export function DesktopCursorLens() {
  const ringRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const finePointer = window.matchMedia?.('(pointer: fine)').matches;
    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
    if (!finePointer || reduced) return;

    const el = ringRef.current;
    if (!el) return;

    let tx = -100;
    let ty = -100;
    let cx = -100;
    let cy = -100;
    let active = false;
    let hoveringInteractive = false;
    let rafId = 0;

    const tick = () => {
      cx += (tx - cx) * 0.2;
      cy += (ty - cy) * 0.2;
      const scale = hoveringInteractive ? 1.55 : 1;
      el.style.opacity = active ? '1' : '0';
      el.style.transform = `translate3d(${cx - 12}px, ${cy - 12}px, 0) scale(${scale})`;
      rafId = requestAnimationFrame(tick);
    };

    const onMove = (e: PointerEvent) => {
      tx = e.clientX;
      ty = e.clientY;
      active = true;
      const target = e.target as HTMLElement | null;
      hoveringInteractive = Boolean(target?.closest('a, button, [role="tab"], input'));
    };

    const onLeave = () => {
      active = false;
    };

    window.addEventListener('pointermove', onMove, { passive: true });
    window.addEventListener('pointerleave', onLeave);
    rafId = requestAnimationFrame(tick);

    return () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerleave', onLeave);
      cancelAnimationFrame(rafId);
    };
  }, []);

  return (
    <div
      ref={ringRef}
      aria-hidden="true"
      className="pointer-events-none fixed top-0 left-0 z-50 hidden md:block h-6 w-6 rounded-full border border-[#C4A574]/65 opacity-0 transition-[width,height] duration-150 will-change-transform"
    />
  );
}
