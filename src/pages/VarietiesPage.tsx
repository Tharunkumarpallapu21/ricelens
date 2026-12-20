import { useEffect, useMemo, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { AnimatePresence, motion } from 'motion/react';
import { ArrowLeftRight, Microscope, Search, ZoomIn } from 'lucide-react';
import { loadSupportedVarieties } from '@/utils/varieties';
import { MOTION_EASE } from '@/utils/motion';
import type { DynamicVarietyItem } from '@/types/grainvision';

/**
 * Screen 07 — Dynamic Macro Grain Experience (Varieties Gallery).
 * Automatically populated from the validated model's metadata.json so
 * frontend, model labels, and gallery remain synchronized across all varieties.
 */
export function VarietiesPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const [varieties, setVarieties] = useState<DynamicVarietyItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState('');
  const [selectedId, setSelectedId] = useState<string>('');
  const [magnified, setMagnified] = useState(false);
  const [compareMode, setCompareMode] = useState(false);
  const [compareRightId, setCompareRightId] = useState<string>('');
  const [tilt, setTilt] = useState({ rx: 0, ry: 0 });
  const stageRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let active = true;
    loadSupportedVarieties()
      .then((list) => {
        if (!active) return;
        setVarieties(list);
        const param = searchParams.get('variety');
        const match = param
          ? list.find((v) => v.id === param.toLowerCase() || v.name.toLowerCase() === param.toLowerCase())
          : undefined;
        setSelectedId((match ?? list[0])?.id ?? '');
        setCompareRightId((list.find((v) => v.id === 'basmati') ?? list[1] ?? list[0])?.id ?? '');
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : 'Unable to load varieties.');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [searchParams]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return varieties;
    return varieties.filter((v) => v.name.toLowerCase().includes(q));
  }, [varieties, query]);

  const selected = useMemo(
    () => varieties.find((v) => v.id === selectedId) ?? filtered[0] ?? varieties[0],
    [varieties, filtered, selectedId],
  );

  const compareRight = useMemo(
    () => varieties.find((v) => v.id === compareRightId) ?? varieties[1] ?? varieties[0],
    [varieties, compareRightId],
  );

  const handleSelect = (item: DynamicVarietyItem) => {
    setSelectedId(item.id);
    setMagnified(false);
    setSearchParams({ variety: item.id }, { replace: true });
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return;
    const rect = stageRef.current?.getBoundingClientRect();
    if (!rect) return;
    const nx = (e.clientX - rect.left) / rect.width - 0.5;
    const ny = (e.clientY - rect.top) / rect.height - 0.5;
    setTilt({ rx: -ny * 7, ry: nx * 7 });
  };

  return (
    <div className="gv-container py-8 md:py-12 space-y-8">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-baseline gap-3">
          <h1 className="font-display text-[clamp(1.75rem,3vw,2.4rem)] font-semibold tracking-[-0.03em] m-0">
            Varieties
          </h1>
          {varieties.length > 0 && (
            <span className="font-mono-tech text-[12px] text-[var(--text-muted)]">
              {varieties.length} supported
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2.5 w-full sm:w-auto">
          <div className="relative flex-1 sm:w-64">
            <Search
              size={14}
              className="absolute left-3 top-1/2 -translate-y-1/2 text-[var(--text-muted)]"
              aria-hidden="true"
            />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filter varieties…"
              aria-label="Filter supported rice varieties"
              className="gv-input w-full pl-9"
            />
          </div>
          <button
            type="button"
            onClick={() => setCompareMode((c) => !c)}
            aria-pressed={compareMode}
            className="gv-btn-secondary shrink-0"
          >
            <ArrowLeftRight size={14} aria-hidden="true" />
            <span>{compareMode ? 'Single view' : 'Compare'}</span>
          </button>
        </div>
      </div>

      {loading && <p className="text-[14px] text-[var(--text-muted)]">Loading varieties…</p>}
      {error && <p className="text-[14px] text-[var(--status-danger)]">{error}</p>}

      {!loading && !error && (
        <>
          {/* Horizontal Specimen Exploration Strip */}
          <div
            role="tablist"
            aria-label="Supported rice varieties"
            className="flex items-center gap-2.5 overflow-x-auto pb-2"
          >
            {filtered.map((v) => {
              const active = selected?.id === v.id;
              return (
                <button
                  key={v.id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => handleSelect(v)}
                  className={[
                    'shrink-0 flex items-center gap-2.5 pr-4 pl-2 py-1.5 rounded-full border cursor-pointer transition-colors',
                    active
                      ? 'bg-[var(--btn-primary-bg)] text-[var(--btn-primary-text)] border-[var(--btn-primary-bg)]'
                      : 'bg-[var(--bg-surface)] text-[var(--text-secondary)] border-[var(--border-subtle)] hover:border-[var(--border-strong)]',
                  ].join(' ')}
                >
                  <img
                    src={v.image}
                    alt=""
                    aria-hidden="true"
                    className="w-7 h-7 rounded-full object-cover bg-[#080C0A]"
                    loading="lazy"
                  />
                  <span className="font-display text-[13.5px] font-medium whitespace-nowrap">
                    {v.name}
                  </span>
                </button>
              );
            })}
          </div>

          {/* Macro Specimen Stage or Side-by-Side Comparison */}
          {compareMode && selected && compareRight ? (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              {[
                { item: selected, label: 'Primary specimen', editable: false },
                { item: compareRight, label: 'Comparison specimen', editable: true },
              ].map(({ item, label, editable }) => (
                <div
                  key={label}
                  className="rounded-[20px] border border-[var(--border-subtle)] bg-[var(--bg-surface)] overflow-hidden"
                >
                  <div className="p-4 border-b border-[var(--border-subtle)] flex items-center justify-between gap-3">
                    <div>
                      <span className="gv-eyebrow block">{label}</span>
                      {editable ? (
                        <select
                          aria-label="Select comparison variety"
                          value={compareRightId}
                          onChange={(e) => setCompareRightId(e.target.value)}
                          className="gv-input mt-1 py-1 text-[14px] font-display font-semibold"
                        >
                          {varieties.map((v) => (
                            <option key={v.id} value={v.id}>
                              {v.name}
                            </option>
                          ))}
                        </select>
                      ) : (
                        <h2 className="font-display text-[20px] font-semibold m-0 mt-0.5">
                          {item.name}
                        </h2>
                      )}
                    </div>
                    <button
                      type="button"
                      onClick={() => setMagnified((m) => !m)}
                      className="gv-btn-ghost h-8 px-2.5 text-[11.5px] font-mono-tech border border-[var(--border-subtle)] rounded-full"
                    >
                      <ZoomIn size={12} aria-hidden="true" />
                      <span>{magnified ? '1.65×' : '1.0×'}</span>
                    </button>
                  </div>
                  <div className="aspect-[4/3] bg-[#080C0A] overflow-hidden">
                    <img
                      src={item.image}
                      alt={`${item.name} comparison specimen`}
                      className="w-full h-full object-cover transition-transform duration-500"
                      style={{ transform: magnified ? 'scale(1.65)' : 'scale(1)' }}
                    />
                  </div>
                  <div className="p-4 flex items-center justify-between text-[12.5px] text-[var(--text-secondary)]">
                    <span className="font-mono-tech">{item.sampleCount} samples</span>
                    <span>{item.license || 'Open research'}</span>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            selected && (
            <AnimatePresence mode="wait">
              <motion.div
                key={selected.id}
                initial={{ opacity: 0, y: 12 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -8 }}
                transition={{ duration: 0.3, ease: MOTION_EASE.editorial }}
                className="grid grid-cols-1 lg:grid-cols-12 gap-8 lg:gap-12 items-center"
              >
                <div className="lg:col-span-6" style={{ perspective: 1000 }}>
                  <motion.div
                    ref={stageRef}
                    onPointerMove={handlePointerMove}
                    onPointerLeave={() => setTilt({ rx: 0, ry: 0 })}
                    onClick={() => setMagnified((m) => !m)}
                    animate={{ rotateX: tilt.rx, rotateY: tilt.ry }}
                    transition={{ type: 'spring', stiffness: 220, damping: 24 }}
                    className="relative aspect-square rounded-[22px] overflow-hidden bg-[#080C0A] border border-[var(--border-default)] cursor-zoom-in select-none shadow-[var(--shadow-sm)]"
                  >
                    <img
                      src={selected.image}
                      alt={`${selected.name} reference grain`}
                      className="w-full h-full object-cover transition-transform duration-500 ease-out"
                      style={{ transform: magnified ? 'scale(1.65)' : 'scale(1)' }}
                    />
                    <span className="absolute bottom-4 right-4 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-[#171D19]/85 border border-[#DDE3DA]/18 font-mono-tech text-[11px] text-[#DDE3DA]">
                      <ZoomIn size={13} aria-hidden="true" />
                      <span>{magnified ? '1.65×' : '1.0×'}</span>
                    </span>
                  </motion.div>
                </div>

                <div className="lg:col-span-6 space-y-6">
                  <div className="space-y-2">
                    <span className="gv-eyebrow">Class #{selected.classIndex + 1}</span>
                    <h2 className="font-display text-[clamp(2.2rem,4.2vw,3.2rem)] font-semibold tracking-[-0.04em] leading-none m-0">
                      {selected.name}
                    </h2>
                  </div>

                  <dl className="grid grid-cols-2 gap-x-6 gap-y-4 border-y border-[var(--border-subtle)] py-5 m-0 text-[13.5px]">
                    <div>
                      <dt className="gv-eyebrow">Validated samples</dt>
                      <dd className="m-0 mt-1 font-mono-tech font-medium">{selected.sampleCount}</dd>
                    </div>
                    <div>
                      <dt className="gv-eyebrow">License</dt>
                      <dd className="m-0 mt-1">{selected.license || 'Open research'}</dd>
                    </div>
                  </dl>

                  <div className="pt-1 flex flex-wrap gap-3">
                    <Link to="/camera" className="gv-btn-primary">
                      <Microscope size={15} aria-hidden="true" />
                      <span>Identify with camera</span>
                    </Link>
                    <Link to="/inspect" className="gv-btn-secondary">
                      <span>Upload photograph</span>
                    </Link>
                  </div>
                </div>
              </motion.div>
            </AnimatePresence>
            )
          )}
        </>
      )}
    </div>
  );
}
