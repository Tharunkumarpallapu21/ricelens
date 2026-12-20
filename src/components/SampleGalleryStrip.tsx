import { RICE_VARIETIES } from '@/utils/varieties';
import type { RiceVariety } from '@/types/grainvision';

export interface HeldOutSample {
  id: string;
  label: string;
  trueVariety: RiceVariety;
  url: string;
  fileName: string;
}

export const HELD_OUT_SAMPLES: HeldOutSample[] = RICE_VARIETIES.map((variety) => ({
  id: `${variety.toLowerCase()}-test-1`,
  label: variety,
  trueVariety: variety,
  url: `/images/samples/${variety.toLowerCase()}-test-1.jpg`,
  fileName: `${variety.toLowerCase()}-test-1.jpg`,
}));

interface SampleGalleryStripProps {
  onSelectSample: (sample: HeldOutSample) => void;
  disabled?: boolean;
}

export function SampleGalleryStrip({ onSelectSample, disabled }: SampleGalleryStripProps) {
  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between gap-2">
        <span className="gv-eyebrow">Sample specimens</span>
      </div>
      <div className="grid grid-cols-5 gap-2">
        {HELD_OUT_SAMPLES.map((sample) => (
          <button
            key={sample.id}
            type="button"
            disabled={disabled}
            onClick={() => onSelectSample(sample)}
            className="group flex flex-col items-center gap-1 p-1 border border-[var(--border-subtle)] hover:border-[var(--border-strong)] bg-[var(--bg-surface)] rounded-[2px] cursor-pointer disabled:opacity-50"
            title={`Load held-out ${sample.trueVariety} test specimen`}
            aria-label={`Load held-out ${sample.trueVariety} test specimen`}
          >
            <div className="w-full aspect-square overflow-hidden bg-[#0e1210]">
              <img
                src={sample.url}
                alt={`Held-out ${sample.trueVariety} rice grain test image`}
                className="w-full h-full object-cover group-hover:scale-105 transition-transform"
                loading="lazy"
              />
            </div>
            <span className="font-mono-tech text-[10px] text-[var(--text-secondary)] truncate max-w-full">
              {sample.label}
            </span>
          </button>
        ))}
      </div>
    </div>
  );
}
