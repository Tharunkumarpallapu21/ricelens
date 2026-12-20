import type { ClassScore, RecognitionOutcome } from '@/types/grainvision';

interface Top5ConfidenceChartProps {
  scores: ClassScore[];
  outcome: RecognitionOutcome;
  ricePresenceScore: number;
  maxCosineSimilarity: number;
  oodThreshold?: number;
  variant?: 'default' | 'optical';
}

/**
 * Accessible Top-5 cultivar probability bar chart with WCAG 2.1 AA contrast
 * and Stage 1 / 256-D OOD trust indicators for uncertain or out-of-distribution states.
 */
export function Top5ConfidenceChart({
  scores,
  outcome,
  ricePresenceScore,
  maxCosineSimilarity,
  oodThreshold = 0.8243,
  variant = 'default',
}: Top5ConfidenceChartProps) {
  const top5 = scores.slice(0, 5);
  if (top5.length === 0) {
    return null;
  }

  const isOptical = variant === 'optical';
  const showTrustNote =
    outcome === 'uncertain' || outcome === 'unknown_variety' || outcome === 'no_rice_detected';

  return (
    <section
      aria-label="Top-5 cultivar confidence distribution"
      className={isOptical ? 'space-y-2 pt-2 border-t border-[#DDE3DA]/12' : 'space-y-2.5'}
    >
      <div className="flex items-center justify-between gap-2">
        <span
          className={
            isOptical
              ? 'text-[10.5px] font-semibold uppercase tracking-[0.12em] text-[#A9B69A]'
              : 'gv-eyebrow block'
          }
        >
          Top-5 candidates
        </span>
        {showTrustNote && (
          <span
            className="font-mono-tech text-[11px]"
            style={{
              color: isOptical ? '#E8DFC8' : 'var(--status-warn)',
            }}
          >
            Presence {(ricePresenceScore * 100).toFixed(0)}% · Cosine {maxCosineSimilarity.toFixed(2)}
          </span>
        )}
      </div>

      <div role="list" className="space-y-2">
        {top5.map((item, idx) => {
          const pct = Math.max(0, Math.min(100, Number((item.probability * 100).toFixed(1))));
          const isTop = idx === 0 && outcome !== 'unknown_variety';
          const barColor = isTop
            ? outcome === 'uncertain'
              ? isOptical
                ? '#E0A53E'
                : 'var(--status-warn)'
              : isOptical
                ? '#A3E635'
                : 'var(--accent-primary, #193C30)'
            : isOptical
              ? 'rgba(221, 227, 218, 0.35)'
              : 'rgba(17, 19, 16, 0.24)';

          return (
            <div key={item.variety} role="listitem" className="space-y-1">
              <div className="flex items-center justify-between gap-3 text-[12.5px]">
                <span
                  className={
                    isTop
                      ? isOptical
                        ? 'font-semibold text-[#FFFFFF] truncate'
                        : 'font-semibold text-[var(--text-primary)] truncate'
                      : isOptical
                        ? 'text-[#DDE3DA] truncate'
                        : 'text-[var(--text-secondary)] truncate'
                  }
                >
                  {item.variety}
                </span>
                <span
                  className="font-mono-tech tabular-nums shrink-0"
                  style={{
                    color: isTop
                      ? isOptical
                        ? '#FFFFFF'
                        : 'var(--text-primary)'
                      : isOptical
                        ? '#DDE3DA'
                        : 'var(--text-secondary)',
                  }}
                >
                  {pct.toFixed(1)}%
                </span>
              </div>

              <div
                role="progressbar"
                aria-label={`${item.variety} confidence`}
                aria-valuenow={pct}
                aria-valuemin={0}
                aria-valuemax={100}
                className="h-1.5 w-full rounded-full overflow-hidden"
                style={{
                  backgroundColor: isOptical
                    ? 'rgba(221, 227, 218, 0.14)'
                    : 'var(--border-subtle)',
                }}
              >
                <div
                  className="h-full rounded-full transition-[width] duration-300"
                  style={{
                    width: `${Math.max(pct, 1.5)}%`,
                    backgroundColor: barColor,
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>

      {showTrustNote && (
        <p
          role="note"
          className="text-[11.5px] leading-snug m-0 pt-0.5"
          style={{
            color: isOptical ? '#DDE3DA' : 'var(--text-secondary)',
          }}
        >
          {outcome === 'unknown_variety'
            ? `Rice detected (${(ricePresenceScore * 100).toFixed(0)}%), but embedding similarity (${maxCosineSimilarity.toFixed(2)}) is below the ${oodThreshold.toFixed(2)} cultivar centroid threshold.`
            : `Presence score ${(ricePresenceScore * 100).toFixed(0)}% · centroid cosine similarity ${maxCosineSimilarity.toFixed(2)}. Manual verification recommended.`}
        </p>
      )}
    </section>
  );
}
