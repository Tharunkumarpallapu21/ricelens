import type { Transition } from 'motion/react';

/**
 * GrainVision Studio — Centralized Motion Tokens
 *
 * Calibrated for calm, precise scientific craftsmanship inspired by
 * Google Antigravity's damped orbital pacing and editorial restraint.
 */

export const MOTION_EASE = {
  /** Primary editorial settle: fast initial lift, long quiet deceleration */
  editorial: [0.22, 1, 0.36, 1] as const,
  /** Soft exit / retraction */
  exit: [0.4, 0, 0.2, 1] as const,
  /** Crisp UI state switch */
  snappy: [0.16, 1, 0.3, 1] as const,
};

export const MOTION_DURATION = {
  micro: 0.18,
  fast: 0.32,
  base: 0.55,
  slow: 0.8,
  intro: 1.25,
};

export const MOTION_STAGGER = {
  words: 0.048,
  items: 0.06,
  cards: 0.075,
};

export const MOTION_SPRING: Record<'nav' | 'panel' | 'gentle', Transition> = {
  nav: { type: 'spring', stiffness: 420, damping: 38, mass: 0.8 },
  panel: { type: 'spring', stiffness: 320, damping: 34, mass: 0.9 },
  gentle: { type: 'spring', stiffness: 180, damping: 28, mass: 1 },
};

export const MOTION_VIEWPORT = {
  once: true,
  amount: 'some' as const,
  margin: '-32px',
};

export const editorialTransition = (delay = 0, duration = MOTION_DURATION.base): Transition => ({
  duration,
  delay,
  ease: MOTION_EASE.editorial,
});
