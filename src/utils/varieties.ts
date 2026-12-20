import type { DynamicVarietyItem, ModelMetadata, RiceVariety } from '@/types/grainvision';

export const RICE_VARIETIES: RiceVariety[] = [
  'Arborio',
  'Basmati',
  'Ipsala',
  'Jasmine',
  'Karacadag',
];

export const VARIETY_COLORS: Record<string, string> = {
  Arborio: '#193C30',
  Basmati: '#C4A574',
  Ipsala: '#4E6B52',
  Jasmine: '#3D6B7C',
  Karacadag: '#8C4F3E',
};

let cachedVarieties: DynamicVarietyItem[] | null = null;

/**
 * Dynamically fetch all validated supported varieties from the trained
 * model's metadata.json so frontend, model labels, and gallery stay synchronized.
 */
export async function loadSupportedVarieties(): Promise<DynamicVarietyItem[]> {
  if (cachedVarieties) return cachedVarieties;
  const resp = await fetch('/models/metadata.json', { cache: 'no-cache' });
  if (!resp.ok) {
    throw new Error(`Unable to load model varieties (HTTP ${resp.status}).`);
  }
  const meta = (await resp.json()) as ModelMetadata;
  if (meta.varieties && meta.varieties.length > 0) {
    cachedVarieties = meta.varieties;
    return cachedVarieties;
  }
  // Fallback derived directly from metadata.classes
  cachedVarieties = meta.classes.map((name, idx) => ({
    id: name.toLowerCase().replace(/[^a-z0-9]+/g, '-'),
    name,
    classIndex: idx,
    image: `/images/varieties/${name.toLowerCase().replace(/[^a-z0-9]+/g, '-')}.jpg`,
    sampleCount: 0,
    sources: [],
    license: 'Open research dataset',
  }));
  return cachedVarieties;
}
