import { useEffect, useRef, useState, type ReactNode } from 'react';

interface CinematicHeadlineProps {
  text: string;
  as?: 'h1' | 'h2';
  className?: string;
  immediate?: boolean;
  charDelayMs?: number;
  onComplete?: () => void;
}

/**
 * Fixed-position character-by-character typewriter with a thin moving vertical caret.
 * Reserves the exact multi-line dimensions of the full headline from frame 0
 * (zero layout shift, zero word-wrap jump, zero bounce/rotation/blur) and plays
 * once per page visit. Respects prefers-reduced-motion.
 */
export function CinematicHeadline({
  text,
  as = 'h2',
  className = '',
  immediate = false,
  charDelayMs = 45,
  onComplete,
}: CinematicHeadlineProps) {
  const ref = useRef<HTMLHeadingElement | null>(null);
  const totalChars = text.length;

  const [reducedMotion] = useState<boolean>(() => {
    if (typeof window === 'undefined') return true;
    return Boolean(window.matchMedia?.('(prefers-reduced-motion: reduce)').matches);
  });

  const [started, setStarted] = useState<boolean>(() => reducedMotion || immediate);
  const [revealedCount, setRevealedCount] = useState<number>(() =>
    reducedMotion ? totalChars : 0,
  );
  const completedRef = useRef<boolean>(reducedMotion);

  // Trigger subsequent headlines once when they enter the viewport
  useEffect(() => {
    if (reducedMotion || immediate || started) return;
    const el = ref.current;
    if (!el) return;

    const io = new IntersectionObserver(
      ([entry]) => {
        if (entry?.isIntersecting) {
          setStarted(true);
          io.disconnect();
        }
      },
      { threshold: 0.35 },
    );
    io.observe(el);
    return () => io.disconnect();
  }, [reducedMotion, immediate, started]);

  // Sequential character-by-character reveal at ~45ms/char
  useEffect(() => {
    if (reducedMotion) {
      if (!completedRef.current) {
        completedRef.current = true;
        onComplete?.();
      }
      return;
    }
    if (!started) return;
    if (revealedCount >= totalChars) {
      if (!completedRef.current) {
        completedRef.current = true;
        onComplete?.();
      }
      return;
    }

    const timer = window.setTimeout(() => {
      setRevealedCount((c) => Math.min(totalChars, c + 1));
    }, charDelayMs);

    return () => window.clearTimeout(timer);
  }, [started, revealedCount, totalChars, charDelayMs, reducedMotion, onComplete]);

  const Tag = as;
  const isTyping = started && revealedCount > 0 && revealedCount < totalChars;
  const tokens = text.split(' ');
  let globalIdx = 0;

  return (
    <Tag ref={ref} aria-label={text} className={className}>
      {tokens.map((word, wIdx) => {
        const wordChars = Array.from(word);
        const wordNode = (
          <span key={`${word}-${wIdx}`} aria-hidden="true" className="inline-block whitespace-nowrap">
            {wordChars.map((ch) => {
              const idx = globalIdx++;
              const visible = idx < revealedCount;
              const showCaretAfter = isTyping && idx === revealedCount - 1;
              return (
                <span key={idx} className={visible ? 'opacity-100' : 'opacity-0'}>
                  {ch}
                  {showCaretAfter && (
                    <span
                      aria-hidden="true"
                      className="inline-block relative w-0 h-[0.88em] align-[-0.06em]"
                    >
                      <span className="absolute left-[1px] top-0 bottom-0 w-[2px] bg-current" />
                    </span>
                  )}
                </span>
              );
            })}
          </span>
        );

        let spaceNode: ReactNode = null;
        if (wIdx < tokens.length - 1) {
          const spaceIdx = globalIdx++;
          const visible = spaceIdx < revealedCount;
          const showCaretAfter = isTyping && spaceIdx === revealedCount - 1;
          spaceNode = (
            <span
              key={`sp-${spaceIdx}`}
              aria-hidden="true"
              className={visible ? 'opacity-100' : 'opacity-0'}
            >
              {' '}
              {showCaretAfter && (
                <span
                  aria-hidden="true"
                  className="inline-block relative w-0 h-[0.88em] align-[-0.06em]"
                >
                  <span className="absolute left-[1px] top-0 bottom-0 w-[2px] bg-current" />
                </span>
              )}
            </span>
          );
        }

        return (
          <span key={`tok-${wIdx}`} aria-hidden="true">
            {wordNode}
            {spaceNode}
          </span>
        );
      })}
    </Tag>
  );
}
