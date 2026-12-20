import { describe, expect, it } from 'vitest';
import {
  buildSafeCsv,
  sanitizeCsvCell,
  sanitizeFileName,
  validateImageFile,
} from '@/utils/security';

describe('security utilities', () => {
  it('guards against CSV formula injection payloads', () => {
    expect(sanitizeCsvCell('=CMD|"/C calc"!A0')).toBe(`"'=CMD|""/C calc""!A0"`);
    expect(sanitizeCsvCell('+1+1')).toBe(`"'+1+1"`);
    expect(sanitizeCsvCell('-2+3')).toBe(`"'-2+3"`);
    expect(sanitizeCsvCell('@SUM(A1:A2)')).toBe(`"'@SUM(A1:A2)"`);
    expect(sanitizeCsvCell('Basmati')).toBe(`"Basmati"`);
  });

  it('builds escaped multi-row CSV with CRLF line endings', () => {
    const csv = buildSafeCsv(
      ['File', 'Variety'],
      [['=evil.jpg', 'Jasmine'], ['grain, "01".jpg', 'Arborio']],
    );
    const lines = csv.split('\r\n');
    expect(lines).toHaveLength(3);
    expect(lines[1]).toBe(`"'=evil.jpg","Jasmine"`);
    expect(lines[2]).toBe(`"grain, ""01"".jpg","Arborio"`);
  });

  it('sanitizes dangerous characters from download filenames', () => {
    expect(sanitizeFileName('../../evil/report?.json')).toBe('.._.._evil_report_.json');
  });

  it('rejects empty files', async () => {
    const empty = new File([], 'empty.jpg', { type: 'image/jpeg' });
    const res = await validateImageFile(empty);
    expect(res.valid).toBe(false);
    expect(res.error).toMatch(/empty/i);
  });

  it('rejects unsupported MIME types and extensions', async () => {
    const pdf = new File([new Uint8Array(64)], 'paper.pdf', { type: 'application/pdf' });
    const res = await validateImageFile(pdf);
    expect(res.valid).toBe(false);
  });

  it('rejects spoofed JPEG extension with invalid magic bytes', async () => {
    const fake = new File([new TextEncoder().encode('not a real jpeg image data')], 'fake.jpg', {
      type: 'image/jpeg',
    });
    const res = await validateImageFile(fake);
    expect(res.valid).toBe(false);
    expect(res.error).toMatch(/signature/i);
  });

  it('accepts valid JPEG magic bytes', async () => {
    const bytes = new Uint8Array(32);
    bytes[0] = 0xff;
    bytes[1] = 0xd8;
    bytes[2] = 0xff;
    bytes[3] = 0xe0;
    const valid = new File([bytes], 'grain.jpg', { type: 'image/jpeg' });
    const res = await validateImageFile(valid);
    expect(res.valid).toBe(true);
  });
});
