import type { RecognitionOutcome } from '@/types/grainvision';
import { sanitizeFileName, triggerDownload } from '@/utils/security';

export interface TelemetryEntry {
  timestamp: string;
  backend: string;
  stage1Ms: number;
  totalMs: number;
  outcome: RecognitionOutcome | 'error';
  error?: string;
}

const STORAGE_KEY = 'ricelens_telemetry_v1';
const MAX_ENTRIES = 100;

function readBuffer(): TelemetryEntry[] {
  try {
    if (typeof localStorage === 'undefined') return [];
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as TelemetryEntry[]) : [];
  } catch {
    return [];
  }
}

function writeBuffer(entries: TelemetryEntry[]): void {
  try {
    if (typeof localStorage === 'undefined') return;
    const capped = entries.slice(-MAX_ENTRIES);
    localStorage.setItem(STORAGE_KEY, JSON.stringify(capped));
  } catch {
    // Ignore storage quota or private browsing errors
  }
}

export function recordInferenceTelemetry(entry: Omit<TelemetryEntry, 'timestamp'>): void {
  const next: TelemetryEntry = {
    ...entry,
    stage1Ms: Number(entry.stage1Ms.toFixed(1)),
    totalMs: Number(entry.totalMs.toFixed(1)),
    timestamp: new Date().toISOString(),
  };
  const buf = readBuffer();
  buf.push(next);
  writeBuffer(buf);
}

export function getTelemetryBuffer(): TelemetryEntry[] {
  return readBuffer();
}

export function clearTelemetryBuffer(): void {
  try {
    if (typeof localStorage !== 'undefined') {
      localStorage.removeItem(STORAGE_KEY);
    }
  } catch {
    // Ignore
  }
}

export function exportTelemetryJson(): void {
  const entries = readBuffer();
  const payload = {
    reportType: 'ricelens_anonymous_telemetry',
    schemaVersion: '1.0',
    exportedAt: new Date().toISOString(),
    entryCount: entries.length,
    entries,
  };
  triggerDownload(
    JSON.stringify(payload, null, 2),
    sanitizeFileName(`ricelens-telemetry-${new Date().toISOString().slice(0, 10)}.json`),
    'application/json;charset=utf-8',
  );
}
