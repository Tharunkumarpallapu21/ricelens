import type { ModelMetadata } from '@/types/grainvision';
import type { WorkerRequest, WorkerResponse } from '@/workers/inference.worker';

export interface WorkerInitResult {
  metadata: ModelMetadata;
  backend: string;
}

export interface WorkerClassifyResult {
  ricePresenceScore: number;
  maxCosineSimilarity: number;
  energyScore?: number;
  calibratedProbs: number[];
  stage1Ms: number;
  totalMs: number;
  backend: string;
}

interface PendingCall {
  resolve: (value: unknown) => void;
  reject: (err: Error) => void;
  onProgress?: (p: { fraction: number; label: string }) => void;
}

type WorkerRequestPayload =
  | { type: 'init'; metadataUrl?: string }
  | { type: 'classify'; bitmap: ImageBitmap }
  | { type: 'dispose' };

class InferenceWorkerClient {
  private worker: Worker | null = null;
  private nextId = 1;
  private pending = new Map<number, PendingCall>();

  isSupported(): boolean {
    return (
      typeof Worker !== 'undefined' &&
      typeof OffscreenCanvas !== 'undefined' &&
      typeof createImageBitmap === 'function'
    );
  }

  private getOrCreateWorker(): Worker {
    if (this.worker) return this.worker;
    const w = new Worker(new URL('../workers/inference.worker.ts', import.meta.url), {
      type: 'module',
    });
    w.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const msg = event.data;
      const entry = this.pending.get(msg.id);
      if (!entry) return;

      if (msg.type === 'progress') {
        entry.onProgress?.({ fraction: msg.fraction, label: msg.label });
        return;
      }

      this.pending.delete(msg.id);
      if (msg.type === 'error') {
        entry.reject(new Error(msg.message));
      } else if (msg.type === 'ready') {
        entry.resolve({ metadata: msg.metadata, backend: msg.backend } satisfies WorkerInitResult);
      } else if (msg.type === 'result') {
        entry.resolve({
          ricePresenceScore: msg.ricePresenceScore,
          maxCosineSimilarity: msg.maxCosineSimilarity,
          energyScore: msg.energyScore,
          calibratedProbs: msg.calibratedProbs,
          stage1Ms: msg.stage1Ms,
          totalMs: msg.totalMs,
          backend: msg.backend,
        } satisfies WorkerClassifyResult);
      } else if (msg.type === 'disposed') {
        entry.resolve(undefined);
      }
    };
    w.onerror = (err) => {
      const error = new Error(err.message || 'Inference worker crashed.');
      for (const [, entry] of this.pending) {
        entry.reject(error);
      }
      this.pending.clear();
      this.worker = null;
    };
    this.worker = w;
    return w;
  }

  private call<T>(
    payload: WorkerRequestPayload,
    transfer: Transferable[] = [],
    onProgress?: (p: { fraction: number; label: string }) => void,
  ): Promise<T> {
    const worker = this.getOrCreateWorker();
    const id = this.nextId++;
    return new Promise<T>((resolve, reject) => {
      this.pending.set(id, {
        resolve: resolve as (v: unknown) => void,
        reject,
        onProgress,
      });
      worker.postMessage({ ...payload, id } as WorkerRequest, transfer);
    });
  }

  init(onProgress?: (p: { fraction: number; label: string }) => void): Promise<WorkerInitResult> {
    return this.call<WorkerInitResult>({ type: 'init' }, [], onProgress);
  }

  classifyBitmap(bitmap: ImageBitmap): Promise<WorkerClassifyResult> {
    return this.call<WorkerClassifyResult>({ type: 'classify', bitmap }, [bitmap]);
  }

  async dispose(): Promise<void> {
    if (!this.worker) return;
    try {
      await this.call<void>({ type: 'dispose' });
    } finally {
      this.worker?.terminate();
      this.worker = null;
      this.pending.clear();
    }
  }
}

export const workerClient = new InferenceWorkerClient();
