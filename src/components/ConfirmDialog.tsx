import { useEffect, useRef } from 'react';
import { AlertTriangle, X } from 'lucide-react';

interface ConfirmDialogProps {
  open: boolean;
  title: string;
  description: string;
  confirmLabel?: string;
  cancelLabel?: string;
  destructive?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}

export function ConfirmDialog({
  open,
  title,
  description,
  confirmLabel = 'Confirm',
  cancelLabel = 'Cancel',
  destructive = true,
  onConfirm,
  onCancel,
}: ConfirmDialogProps) {
  const confirmRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const prevActive = document.activeElement as HTMLElement | null;
    confirmRef.current?.focus();

    const handleKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onCancel();
      }
    };
    window.addEventListener('keydown', handleKey);
    return () => {
      window.removeEventListener('keydown', handleKey);
      prevActive?.focus?.();
    };
  }, [open, onCancel]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{ backgroundColor: 'rgba(14, 19, 16, 0.58)' }}
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) onCancel();
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="gv-confirm-title"
        aria-describedby="gv-confirm-desc"
        className="w-full max-w-md bg-[var(--bg-surface)] border border-[var(--border-default)] rounded-[2px] shadow-[var(--shadow-overlay)] p-6"
      >
        <div className="flex items-start justify-between gap-4">
          <div className="flex items-center gap-2.5">
            {destructive && (
              <AlertTriangle size={18} style={{ color: 'var(--status-danger)' }} aria-hidden="true" />
            )}
            <h2 id="gv-confirm-title" className="font-editorial text-[20px] font-medium m-0">
              {title}
            </h2>
          </div>
          <button
            type="button"
            onClick={onCancel}
            className="gv-btn-ghost p-1 h-8 w-8 -mt-1 -mr-1"
            aria-label="Close dialog"
          >
            <X size={16} />
          </button>
        </div>

        <p id="gv-confirm-desc" className="mt-3 text-[14px] text-[var(--text-secondary)] leading-relaxed">
          {description}
        </p>

        <div className="mt-6 flex items-center justify-end gap-2.5">
          <button type="button" onClick={onCancel} className="gv-btn-secondary">
            {cancelLabel}
          </button>
          <button
            ref={confirmRef}
            type="button"
            onClick={onConfirm}
            className={destructive ? 'gv-btn-danger' : 'gv-btn-primary'}
          >
            {confirmLabel}
          </button>
        </div>
      </div>
    </div>
  );
}
