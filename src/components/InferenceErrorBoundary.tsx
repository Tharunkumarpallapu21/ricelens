import { Component, type ErrorInfo, type ReactNode } from 'react';
import { AlertTriangle, RotateCcw } from 'lucide-react';

interface Props {
  children: ReactNode;
  scope?: string;
}

interface State {
  hasError: boolean;
  message: string;
}

/**
 * Catches runtime, WebGL context-loss, or model-loading failures inside
 * inference routes and presents a WCAG AA accessible recovery UI.
 */
export class InferenceErrorBoundary extends Component<Props, State> {
  state: State = {
    hasError: false,
    message: '',
  };

  static getDerivedStateFromError(error: Error): State {
    return {
      hasError: true,
      message: error?.message || 'Unexpected recognition runtime failure.',
    };
  }

  componentDidCatch(_error: Error, _info: ErrorInfo): void {
    // Error is surfaced cleanly in the recovery UI without leaking internals.
  }

  private handleReload = (): void => {
    window.location.reload();
  };

  render(): ReactNode {
    if (!this.state.hasError) {
      return this.props.children;
    }

    return (
      <div className="gv-container py-16 flex items-center justify-center">
        <div
          role="alert"
          aria-live="assertive"
          className="max-w-md w-full rounded-2xl border border-[#C64242]/40 bg-[var(--bg-surface)] p-7 shadow-sm space-y-5"
        >
          <div className="flex items-start gap-3">
            <AlertTriangle
              size={22}
              className="shrink-0 mt-0.5 text-[#C64242]"
              aria-hidden="true"
            />
            <div className="space-y-1.5">
              <h2 className="font-display text-lg font-semibold text-[var(--text-primary)] m-0">
                {this.props.scope ? `${this.props.scope} interrupted` : 'Inference runtime interrupted'}
              </h2>
              <p className="text-[13.5px] leading-relaxed text-[var(--text-secondary)] m-0">
                {this.state.message}
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={this.handleReload}
            className="gv-btn-primary w-full rounded-full min-h-[44px]"
          >
            <RotateCcw size={15} aria-hidden="true" />
            <span>Reload RiceLens</span>
          </button>
        </div>
      </div>
    );
  }
}
