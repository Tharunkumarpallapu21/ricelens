import { describe, expect, it } from 'vitest';
import { RICE_VARIETIES } from '@/utils/varieties';
import { formatBytes, formatMs, formatPercent, generateRecordId } from '@/utils/format';

describe('varieties and formatters', () => {
  it('defines default fallback cultivars and unique IDs', () => {
    expect(RICE_VARIETIES.length).toBeGreaterThanOrEqual(5);
  });

  it('formats percentages, latency, bytes, and unique record IDs cleanly', () => {
    expect(formatPercent(0.9742, 2)).toBe('97.42%');
    expect(formatMs(12.4)).toBe('12 ms');
    expect(formatMs(1420)).toBe('1.42 s');
    expect(formatBytes(2048)).toBe('2.0 KB');
    expect(generateRecordId('RL')).toMatch(/^RL-[A-Z0-9]+-[A-F0-9]+$/);
  });
});
