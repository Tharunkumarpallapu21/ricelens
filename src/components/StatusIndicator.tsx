interface StatusIndicatorProps {
  tone: 'ok' | 'warn' | 'danger' | 'info' | 'neutral';
  label: string;
}

export function StatusIndicator({ tone, label }: StatusIndicatorProps) {
  const styles: Record<StatusIndicatorProps['tone'], { color: string; bg: string; border: string }> = {
    ok: {
      color: 'var(--status-ok)',
      bg: 'var(--status-ok-bg)',
      border: 'var(--status-ok)',
    },
    warn: {
      color: 'var(--status-warn)',
      bg: 'var(--status-warn-bg)',
      border: 'var(--status-warn)',
    },
    danger: {
      color: 'var(--status-danger)',
      bg: 'var(--status-danger-bg)',
      border: 'var(--status-danger)',
    },
    info: {
      color: 'var(--status-info)',
      bg: 'var(--status-info-bg)',
      border: 'var(--status-info)',
    },
    neutral: {
      color: 'var(--text-secondary)',
      bg: 'var(--bg-surface-subtle)',
      border: 'var(--border-default)',
    },
  };
  const s = styles[tone];
  return (
    <span
      className="inline-flex items-center whitespace-nowrap px-2 py-0.5 font-mono-tech text-[10.5px] font-medium uppercase tracking-[0.06em] rounded-[2px] border"
      style={{
        color: s.color,
        backgroundColor: s.bg,
        borderColor: s.border,
      }}
    >
      {label}
    </span>
  );
}
