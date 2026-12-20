import type { ReactNode } from 'react';
import { motion } from 'motion/react';
import {
  MOTION_DURATION,
  MOTION_EASE,
  MOTION_STAGGER,
  MOTION_VIEWPORT,
} from '@/utils/motion';

interface MaskedHeadlineProps {
  text: string;
  as?: 'h1' | 'h2' | 'h3';
  className?: string;
  delay?: number;
  inView?: boolean;
}

/**
 * Accessible staggered word-by-word masked rise reveal.
 * Preserves semantic heading text cleanly for screen readers and SEO.
 */
export function MaskedHeadline({
  text,
  as = 'h1',
  className = '',
  delay = 0.08,
  inView = false,
}: MaskedHeadlineProps) {
  const words = text.split(' ');
  const Tag = as;

  const animProps = (idx: number) =>
    inView
      ? {
          initial: { y: '108%', opacity: 0 },
          whileInView: { y: '0%', opacity: 1 },
          viewport: MOTION_VIEWPORT,
          transition: {
            duration: 0.68,
            delay: delay + idx * MOTION_STAGGER.words,
            ease: MOTION_EASE.editorial,
          },
        }
      : {
          initial: { y: '108%', opacity: 0 },
          animate: { y: '0%', opacity: 1 },
          transition: {
            duration: 0.72,
            delay: delay + idx * MOTION_STAGGER.words,
            ease: MOTION_EASE.editorial,
          },
        };

  return (
    <Tag className={className} aria-label={text}>
      {words.map((word, idx) => (
        <span
          key={`${word}-${idx}`}
          className="inline-block overflow-hidden align-bottom pb-[0.06em] -mb-[0.06em]"
          aria-hidden="true"
        >
          <motion.span className="inline-block will-change-transform" {...animProps(idx)}>
            {word}
            {idx < words.length - 1 ? '\u00A0' : ''}
          </motion.span>
        </span>
      ))}
    </Tag>
  );
}

interface RevealBlockProps {
  children: ReactNode;
  className?: string;
  delay?: number;
  y?: number;
}

export function RevealBlock({ children, className = '', delay = 0, y = 20 }: RevealBlockProps) {
  return (
    <motion.div
      className={className}
      initial={{ opacity: 0, y }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={MOTION_VIEWPORT}
      transition={{
        duration: MOTION_DURATION.slow,
        delay,
        ease: MOTION_EASE.editorial,
      }}
    >
      {children}
    </motion.div>
  );
}

interface MaskedImageFrameProps {
  children: ReactNode;
  className?: string;
  delay?: number;
}

/**
 * Editorial masked photograph reveal using clip-path + gentle scale settle.
 */
export function MaskedImageFrame({
  children,
  className = '',
  delay = 0.06,
}: MaskedImageFrameProps) {
  return (
    <motion.div
      className={`overflow-hidden ${className}`}
      initial={{ clipPath: 'inset(8% 0% 0% 0%)', opacity: 0.2, scale: 1.03 }}
      whileInView={{ clipPath: 'inset(0% 0% 0% 0%)', opacity: 1, scale: 1 }}
      viewport={MOTION_VIEWPORT}
      transition={{
        duration: 0.85,
        delay,
        ease: MOTION_EASE.editorial,
      }}
    >
      {children}
    </motion.div>
  );
}
