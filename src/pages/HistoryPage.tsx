import { useCallback, useEffect, useMemo, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { Download, Search, Trash2, X } from 'lucide-react';
import {
  clearAllHistory,
  deleteHistoryRecord,
  getAllHistoryRecords,
  updateHistoryReview,
} from '@/storage/historyDb';
import { ConfirmDialog } from '@/components/ConfirmDialog';
import { exportHistoryRecordJson } from '@/utils/exporters';
import { downloadHistoryCsv } from '@/utils/exportReport';
import { formatPercent, formatTimestamp } from '@/utils/format';
import { MOTION_EASE } from '@/utils/motion';
import type { HistoryRecord, ReviewStatus } from '@/types/grainvision';

/**
 * Screen 08 — History (Image-First Visual Timeline).
 * Displays actual locally persisted IndexedDB records with search, review,
 * deletion, and export — zero artificial records or dashboard metrics.
 */
export function HistoryPage() {
  const [records, setRecords] = useState<HistoryRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState('');
  const [varietyFilter, setVarietyFilter] = useState('all');
  const [inspected, setInspected] = useState<HistoryRecord | null>(null);
  const [noteDraft, setNoteDraft] = useState('');
  const [deleteTarget, setDeleteTarget] = useState<HistoryRecord | null>(null);
  const [clearOpen, setClearOpen] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      setRecords(await getAllHistoryRecords());
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const recordedVarieties = useMemo(
    () => Array.from(new Set(records.map((r) => r.predictedVariety))).sort((a, b) => a.localeCompare(b)),
    [records],
  );

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return records.filter((r) => {
      if (varietyFilter !== 'all' && r.predictedVariety !== varietyFilter) return false;
      if (q) {
        const hay = `${r.fileName} ${r.predictedVariety} ${r.notes ?? ''}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [records, search, varietyFilter]);

  const handleOpen = (rec: HistoryRecord) => {
    setInspected(rec);
    setNoteDraft(rec.notes ?? '');
  };

  const handleReview = async (rec: HistoryRecord, status: ReviewStatus) => {
    const updated = await updateHistoryReview(rec.id, status, noteDraft);
    if (updated) {
      setRecords((prev) => prev.map((r) => (r.id === updated.id ? updated : r)));
      setInspected(updated);
    }
  };

  const handleDelete = async () => {
    if (!deleteTarget) return;
    await deleteHistoryRecord(deleteTarget.id);
    setRecords((prev) => prev.filter((r) => r.id !== deleteTarget.id));
    if (inspected?.id === deleteTarget.id) setInspected(null);
    setDeleteTarget(null);
  };

  const handleClear = async () => {
    await clearAllHistory();
    setRecords([]);
    setInspected(null);
    setClearOpen(false);
  };

  return (
    <div className="gv-container py-8 md:py-10 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <h1 className="font-display text-[clamp(1.75rem,3vw,2.4rem)] font-semibold tracking-[-0.03em] m-0">
          History
        </h1>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            className="gv-btn-secondary"
            disabled={filtered.length === 0}
            onClick={() => downloadHistoryCsv(filtered)}
          >
            <Download size={14} aria-hidden="true" />
            <span>Export CSV</span>
          </button>
          <button
            type="button"
            className="gv-btn-danger"
            disabled={records.length === 0}
            onClick={() => setClearOpen(true)}
          >
            <Trash2 size={14} aria-hidden="true" />
            <span>Clear</span>
          </button>
        </div>
      </div>

      {/* Search & Variety Filter */}
      <div className="flex flex-wrap items-center gap-3">
        <div className="relative flex-1 min-w-[210px] max-w-sm">
          <Search
            size={14}
            className="absolute left-3 top-1/2 -translate-y-1/2 text-[var(--text-muted)]"
            aria-hidden="true"
          />
          <input
            type="search"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search variety or filename…"
            aria-label="Search history"
            className="gv-input w-full pl-9"
          />
        </div>

        <select
          className="gv-input"
          aria-label="Filter by variety"
          value={varietyFilter}
          onChange={(e) => setVarietyFilter(e.target.value)}
        >
          <option value="all">All varieties</option>
          {recordedVarieties.map((v) => (
            <option key={v} value={v}>
              {v}
            </option>
          ))}
        </select>
      </div>

      {loading ? (
        <p className="text-[14px] text-[var(--text-muted)] py-8">Loading…</p>
      ) : filtered.length === 0 ? (
        <div className="gv-panel p-12 text-center text-[14px] text-[var(--text-muted)]">
          {records.length === 0
            ? 'No saved identifications yet.'
            : 'No records match the current filter.'}
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {filtered.map((rec) => (
            <motion.article
              key={rec.id}
              layout="position"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.25, ease: MOTION_EASE.editorial }}
              className="group gv-panel overflow-hidden flex flex-col justify-between hover:border-[var(--border-strong)] transition-colors"
            >
              <button
                type="button"
                onClick={() => handleOpen(rec)}
                className="text-left bg-transparent border-0 p-0 cursor-pointer block w-full"
              >
                <div className="aspect-[16/10] bg-[#080C0A] overflow-hidden relative">
                  {rec.thumbnailDataUrl && (
                    <img
                      src={rec.thumbnailDataUrl}
                      alt={`${rec.predictedVariety} specimen`}
                      className="w-full h-full object-cover group-hover:scale-[1.03] transition-transform duration-300"
                    />
                  )}
                  <span
                    className="absolute top-3 right-3 px-2.5 py-0.5 rounded-full font-mono-tech text-[11px] font-medium bg-[#080C0A]/80 text-[#FFFFFF]"
                  >
                    {formatPercent(rec.confidence, 1)}
                  </span>
                </div>
                <div className="p-4 space-y-1">
                  <div className="flex items-baseline justify-between gap-2">
                    <h2 className="font-display text-[20px] font-semibold m-0">
                      {rec.predictedVariety}
                    </h2>
                    <span className="font-mono-tech text-[11px] text-[var(--text-muted)]">
                      {rec.reviewStatus === 'verified'
                        ? 'Verified'
                        : rec.reviewStatus === 'review_required'
                          ? 'Uncertain'
                          : ''}
                    </span>
                  </div>
                  <div className="flex items-center justify-between gap-2 text-[12.5px] text-[var(--text-muted)]">
                    <span className="truncate">{rec.fileName}</span>
                    <span className="font-mono-tech text-[10.5px] uppercase tracking-[0.08em] shrink-0">
                      {rec.source === 'camera' ? 'Camera' : 'Upload'}
                    </span>
                  </div>
                  <p className="font-mono-tech text-[11px] text-[var(--text-muted)] m-0 pt-1">
                    {formatTimestamp(rec.timestamp)}
                  </p>
                </div>
              </button>

              <div className="px-4 py-2.5 border-t border-[var(--border-subtle)] flex items-center justify-end gap-1">
                <button
                  type="button"
                  onClick={() => exportHistoryRecordJson(rec)}
                  className="gv-btn-ghost h-8 w-8 p-0"
                  aria-label={`Export ${rec.fileName}`}
                >
                  <Download size={14} />
                </button>
                <button
                  type="button"
                  onClick={() => setDeleteTarget(rec)}
                  className="gv-btn-ghost h-8 w-8 p-0 text-[var(--status-danger)]"
                  aria-label={`Delete ${rec.fileName}`}
                >
                  <Trash2 size={14} />
                </button>
              </div>
            </motion.article>
          ))}
        </div>
      )}

      {/* Record Inspection Dialog */}
      <AnimatePresence>
        {inspected && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 z-50 flex items-center justify-center p-4"
            style={{ backgroundColor: 'rgba(8, 12, 10, 0.64)' }}
            onClick={(e) => {
              if (e.target === e.currentTarget) setInspected(null);
            }}
          >
            <motion.div
              initial={{ opacity: 0, scale: 0.96, y: 12 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.97, y: 8 }}
              transition={{ duration: 0.25, ease: MOTION_EASE.editorial }}
              role="dialog"
              aria-modal="true"
              aria-labelledby="rl-inspect-title"
              className="w-full max-w-xl bg-[var(--bg-surface)] border border-[var(--border-default)] rounded-[18px] shadow-[var(--shadow-overlay)] p-6 space-y-5"
            >
              <div className="flex items-start justify-between gap-4">
                <div>
                  <span className="gv-eyebrow">
                    {inspected.source === 'camera' ? 'Camera scan · ' : 'Uploaded photo · '}
                    {formatTimestamp(inspected.timestamp)}
                  </span>
                  <h2 id="rl-inspect-title" className="font-display text-[26px] font-semibold m-0">
                    {inspected.predictedVariety} · {formatPercent(inspected.confidence, 1)}
                  </h2>
                </div>
                <button
                  type="button"
                  className="gv-btn-ghost h-8 w-8 p-0"
                  aria-label="Close"
                  onClick={() => setInspected(null)}
                >
                  <X size={16} />
                </button>
              </div>

              <div className="aspect-[16/10] rounded-[12px] overflow-hidden bg-[#080C0A]">
                {inspected.thumbnailDataUrl && (
                  <img
                    src={inspected.thumbnailDataUrl}
                    alt={inspected.fileName}
                    className="w-full h-full object-contain"
                  />
                )}
              </div>

              <div className="space-y-2">
                <label htmlFor="rl-notes" className="gv-eyebrow block">
                  Notes
                </label>
                <textarea
                  id="rl-notes"
                  rows={2}
                  value={noteDraft}
                  onChange={(e) => setNoteDraft(e.target.value)}
                  className="gv-input w-full"
                  placeholder="Optional inspection note…"
                />
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[var(--border-subtle)]">
                <div className="flex gap-2">
                  <button
                    type="button"
                    className="gv-btn-secondary"
                    onClick={() => void handleReview(inspected, 'verified')}
                  >
                    Mark verified
                  </button>
                  <button
                    type="button"
                    className="gv-btn-secondary"
                    onClick={() => void handleReview(inspected, 'flagged')}
                  >
                    Flag
                  </button>
                </div>
                <button
                  type="button"
                  className="gv-btn-primary"
                  onClick={() => exportHistoryRecordJson(inspected)}
                >
                  <Download size={14} aria-hidden="true" />
                  <span>Export</span>
                </button>
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>

      <ConfirmDialog
        open={Boolean(deleteTarget)}
        title="Delete record?"
        description={`Remove ${deleteTarget?.fileName ?? 'this record'} from local browser storage.`}
        confirmLabel="Delete"
        onConfirm={() => void handleDelete()}
        onCancel={() => setDeleteTarget(null)}
      />

      <ConfirmDialog
        open={clearOpen}
        title="Clear all history?"
        description={`Permanently delete all ${records.length} locally saved identifications.`}
        confirmLabel="Clear all"
        onConfirm={() => void handleClear()}
        onCancel={() => setClearOpen(false)}
      />
    </div>
  );
}
