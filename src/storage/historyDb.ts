import { openDB, type DBSchema, type IDBPDatabase } from 'idb';
import type { HistoryRecord, ReviewStatus } from '@/types/grainvision';

interface GrainVisionDB extends DBSchema {
  classifications: {
    key: string;
    value: HistoryRecord;
    indexes: {
      'by-timestamp': string;
      'by-variety': string;
      'by-review': string;
    };
  };
}

const DB_NAME = 'grainvision-studio-db';
const DB_VERSION = 1;
const STORE_NAME = 'classifications';

let dbPromise: Promise<IDBPDatabase<GrainVisionDB>> | null = null;

function getDb(): Promise<IDBPDatabase<GrainVisionDB>> {
  if (!dbPromise) {
    dbPromise = openDB<GrainVisionDB>(DB_NAME, DB_VERSION, {
      upgrade(db) {
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          const store = db.createObjectStore(STORE_NAME, { keyPath: 'id' });
          store.createIndex('by-timestamp', 'timestamp');
          store.createIndex('by-variety', 'predictedVariety');
          store.createIndex('by-review', 'reviewStatus');
        }
      },
    });
  }
  return dbPromise;
}

export async function saveHistoryRecord(record: HistoryRecord): Promise<void> {
  const db = await getDb();
  await db.put(STORE_NAME, record);
}

export async function getAllHistoryRecords(): Promise<HistoryRecord[]> {
  const db = await getDb();
  const rows = await db.getAll(STORE_NAME);
  return rows.sort((a, b) => b.timestamp.localeCompare(a.timestamp));
}

export async function getHistoryRecord(id: string): Promise<HistoryRecord | undefined> {
  const db = await getDb();
  return db.get(STORE_NAME, id);
}

export async function updateHistoryReview(
  id: string,
  reviewStatus: ReviewStatus,
  notes?: string,
): Promise<HistoryRecord | undefined> {
  const db = await getDb();
  const existing = await db.get(STORE_NAME, id);
  if (!existing) return undefined;
  const updated: HistoryRecord = {
    ...existing,
    reviewStatus,
    notes: notes !== undefined ? notes : existing.notes,
  };
  await db.put(STORE_NAME, updated);
  return updated;
}

export async function deleteHistoryRecord(id: string): Promise<void> {
  const db = await getDb();
  await db.delete(STORE_NAME, id);
}

export async function clearAllHistory(): Promise<void> {
  const db = await getDb();
  await db.clear(STORE_NAME);
}

export async function countHistoryRecords(): Promise<number> {
  const db = await getDb();
  return db.count(STORE_NAME);
}
