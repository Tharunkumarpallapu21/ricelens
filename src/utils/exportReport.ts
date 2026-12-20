import type { HistoryRecord } from '@/types/grainvision';
import { buildSafeCsv, sanitizeFileName, triggerDownload } from '@/utils/security';

/**
 * Generate and download a formula-injection-safe CSV lab report of
 * locally persisted RiceLens identification records.
 */
export function downloadHistoryCsv(records: HistoryRecord[]): void {
  const headers = [
    'Record ID',
    'Timestamp',
    'File Name',
    'Source',
    'Outcome',
    'Predicted Variety',
    'Confidence (%)',
    'Presence Score (%)',
    'Quality Status',
    'Review Status',
    'Processing (ms)',
    'Model Version',
    'Uncertainty Reasons',
    'Notes',
  ];

  const rows = records.map((rec) => [
    rec.id,
    rec.timestamp,
    rec.fileName,
    rec.source,
    rec.outcome ?? (rec.reviewStatus === 'review_required' ? 'uncertain' : 'identified'),
    rec.predictedVariety,
    (rec.confidence * 100).toFixed(2),
    rec.ricePresenceScore !== undefined ? (rec.ricePresenceScore * 100).toFixed(1) : '',
    rec.qualityStatus,
    rec.reviewStatus,
    rec.processingDurationMs.toFixed(1),
    rec.modelVersion,
    rec.uncertaintyReasons.join('; '),
    rec.notes ?? '',
  ]);

  const csv = buildSafeCsv(headers, rows);
  triggerDownload(
    csv,
    sanitizeFileName(`ricelens-lab-report-${new Date().toISOString().slice(0, 10)}.csv`),
    'text/csv;charset=utf-8',
  );
}
