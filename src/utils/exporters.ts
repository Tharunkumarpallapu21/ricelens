import type {
  BatchItem,
  EvaluationArtifacts,
  HistoryRecord,
  InferenceResult,
} from '@/types/grainvision';
import { buildSafeCsv, sanitizeFileName, triggerDownload } from '@/utils/security';

export function exportInferenceJson(result: InferenceResult): void {
  const payload = {
    reportType: 'grainvision_single_classification',
    schemaVersion: '1.0',
    generatedAt: new Date().toISOString(),
    disclaimer:
      'Model confidence is a Softmax-derived score (temperature-scaled where fitted on validation data), not a guarantee of biological identity or measured test-set accuracy.',
    record: {
      id: result.id,
      fileName: result.fileName,
      timestamp: result.timestamp,
      modelVersion: result.modelVersion,
      backend: result.backend,
      predictedVariety: result.predictedVariety,
      confidence: result.confidence,
      scores: result.scores,
      processingDurationMs: result.processingDurationMs,
      uncertainty: result.uncertainty,
      imageQuality: result.quality,
      gradCamComputed: result.gradCamAvailable,
      warnings: result.warnings,
    },
  };
  triggerDownload(
    JSON.stringify(payload, null, 2),
    sanitizeFileName(`grainvision-${result.id}-${result.predictedVariety}.json`),
    'application/json;charset=utf-8',
  );
}

export function exportBatchCsv(items: BatchItem[]): void {
  const headers = [
    'Item ID',
    'File Name',
    'Status',
    'Predicted Variety',
    'Confidence (%)',
    'Top-2 Margin (%)',
    'Review Required',
    'Review Status',
    'Quality Status',
    'Processing (ms)',
    'Model Version',
    'Arborio',
    'Basmati',
    'Ipsala',
    'Jasmine',
    'Karacadag',
    'Warnings / Error',
  ];

  const rows = items.map((item) => {
    const r = item.result;
    const scoreOf = (name: string) =>
      r ? (r.scores.find((s) => s.variety === name)?.probability ?? 0).toFixed(4) : '';
    return [
      item.id,
      item.fileName,
      item.status,
      r?.predictedVariety ?? '',
      r ? (r.confidence * 100).toFixed(2) : '',
      r ? (r.uncertainty.margin * 100).toFixed(2) : '',
      r ? (r.uncertainty.requiresReview ? 'Yes' : 'No') : '',
      item.reviewStatus ?? '',
      r?.quality.suitabilityStatus ?? '',
      r ? r.processingDurationMs.toFixed(1) : '',
      r?.modelVersion ?? '',
      scoreOf('Arborio'),
      scoreOf('Basmati'),
      scoreOf('Ipsala'),
      scoreOf('Jasmine'),
      scoreOf('Karacadag'),
      r ? r.warnings.join('; ') : (item.error ?? ''),
    ];
  });

  const csv = buildSafeCsv(headers, rows);
  triggerDownload(
    csv,
    sanitizeFileName(`grainvision-batch-${new Date().toISOString().slice(0, 10)}.csv`),
    'text/csv;charset=utf-8',
  );
}

export function exportBatchJson(items: BatchItem[]): void {
  const completed = items.filter((i) => i.status === 'completed' && i.result);
  const distribution: Record<string, number> = {};
  for (const item of completed) {
    const v = item.result!.predictedVariety ?? item.result!.outcome;
    distribution[v] = (distribution[v] ?? 0) + 1;
  }

  const payload = {
    reportType: 'grainvision_batch_report',
    schemaVersion: '1.0',
    generatedAt: new Date().toISOString(),
    scopeNote:
      'Image-level classification only. Does not perform multi-grain counting or sample purity estimation.',
    summary: {
      totalItems: items.length,
      completed: completed.length,
      failed: items.filter((i) => i.status === 'failed').length,
      cancelled: items.filter((i) => i.status === 'cancelled').length,
      reviewRequired: completed.filter((i) => i.result!.uncertainty.requiresReview).length,
      distribution,
    },
    items: items.map((i) => ({
      id: i.id,
      fileName: i.fileName,
      status: i.status,
      reviewStatus: i.reviewStatus ?? null,
      error: i.error ?? null,
      result: i.result
        ? {
            predictedVariety: i.result.predictedVariety,
            confidence: i.result.confidence,
            scores: i.result.scores,
            uncertainty: i.result.uncertainty,
            qualityStatus: i.result.quality.suitabilityStatus,
            warnings: i.result.warnings,
            processingDurationMs: i.result.processingDurationMs,
            modelVersion: i.result.modelVersion,
          }
        : null,
    })),
  };

  triggerDownload(
    JSON.stringify(payload, null, 2),
    sanitizeFileName(`grainvision-batch-report-${new Date().toISOString().slice(0, 10)}.json`),
    'application/json;charset=utf-8',
  );
}

export function exportHistoryRecordJson(record: HistoryRecord): void {
  const payload = {
    reportType: 'grainvision_history_record',
    schemaVersion: '1.0',
    exportedAt: new Date().toISOString(),
    record: {
      id: record.id,
      fileName: record.fileName,
      timestamp: record.timestamp,
      predictedVariety: record.predictedVariety,
      confidence: record.confidence,
      scores: record.scores,
      uncertaintyReasons: record.uncertaintyReasons,
      qualityStatus: record.qualityStatus,
      qualityWarnings: record.qualityWarnings,
      modelVersion: record.modelVersion,
      processingDurationMs: record.processingDurationMs,
      reviewStatus: record.reviewStatus,
      source: record.source,
      notes: record.notes ?? '',
    },
  };
  triggerDownload(
    JSON.stringify(payload, null, 2),
    sanitizeFileName(`grainvision-record-${record.id}.json`),
    'application/json;charset=utf-8',
  );
}

export function exportHistoryCsv(records: HistoryRecord[]): void {
  const headers = [
    'Record ID',
    'Timestamp',
    'File Name',
    'Source',
    'Predicted Variety',
    'Confidence (%)',
    'Review Status',
    'Quality Status',
    'Model Version',
    'Processing (ms)',
    'Notes',
    'Warnings',
  ];
  const rows = records.map((r) => [
    r.id,
    r.timestamp,
    r.fileName,
    r.source,
    r.predictedVariety,
    (r.confidence * 100).toFixed(2),
    r.reviewStatus,
    r.qualityStatus,
    r.modelVersion,
    r.processingDurationMs.toFixed(1),
    r.notes ?? '',
    [...r.uncertaintyReasons, ...r.qualityWarnings].join('; '),
  ]);
  const csv = buildSafeCsv(headers, rows);
  triggerDownload(
    csv,
    sanitizeFileName(`grainvision-history-${new Date().toISOString().slice(0, 10)}.csv`),
    'text/csv;charset=utf-8',
  );
}

export function exportResearchReportJson(artifacts: EvaluationArtifacts): void {
  triggerDownload(
    JSON.stringify(artifacts, null, 2),
    sanitizeFileName(`grainvision-research-evaluation-${artifacts.modelVersion}.json`),
    'application/json;charset=utf-8',
  );
}
