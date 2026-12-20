import { useEffect, useMemo, useState } from 'react';
import { Download, AlertTriangle } from 'lucide-react';
import { EChartBox } from '@/components/EChartBox';
import { RevealBlock } from '@/components/EditorialReveal';
import { StatusIndicator } from '@/components/StatusIndicator';
import { useTheme } from '@/app/ThemeContext';
import { exportResearchReportJson } from '@/utils/exporters';
import { formatMs, formatPercent } from '@/utils/format';
import { RICE_VARIETIES } from '@/utils/varieties';
import type { EvaluationArtifacts } from '@/types/grainvision';
import type { EChartsOption } from 'echarts';

const TRACEABILITY_MATRIX = [
  {
    req: 'Image acquisition (5 cultivars)',
    source: 'Manuscript §III.A',
    status: 'Verified',
    impl: 'Official Rice Image Dataset (Köklü et al., 2021) prepared by prepare_dataset.py',
  },
  {
    req: 'Consistent resizing & [0,1] normalization',
    source: 'Manuscript §III.B',
    status: 'Verified',
    impl: '96×96 RGB bilinear resize ÷ 255 in both train_cnn.py and modelService.ts',
  },
  {
    req: 'Training-only data augmentation',
    source: 'Manuscript §III.C',
    status: 'Verified',
    impl: 'Random flip, 90° rotation, jitter, and ±6px translation on training split only',
  },
  {
    req: 'CNN hierarchical feature extraction & Softmax',
    source: 'Manuscript §III.E–F',
    status: 'Verified',
    impl: '4-block Conv2D + MaxPooling2D + GlobalAveragePooling2D + 5-class Softmax',
  },
  {
    req: 'Evaluation metrics & confusion matrix',
    source: 'Manuscript §V',
    status: 'Verified',
    impl: 'Generated on stratified held-out test split with zero SHA-256 overlap',
  },
  {
    req: 'Classical ML comparative baselines',
    source: 'Manuscript Table I / §V.F',
    status: 'Improvement',
    impl: 'Random Forest, Multinomial Logistic Reg., Decision Tree & KNN trained on identical split using 25 features',
  },
  {
    req: 'Grad-CAM explainability & opacity overlay',
    source: 'Engineering extension',
    status: 'Improvement',
    impl: 'Real TF.js gradient-weighted class activation maps on last_conv layer',
  },
  {
    req: 'Calibration, uncertainty & input screening',
    source: 'Engineering extension',
    status: 'Improvement',
    impl: 'Validation temperature scaling, margin/entropy checks, blur/exposure heuristics',
  },
  {
    req: 'Manuscript-reported 97.40% figure',
    source: 'Manuscript Fig. V',
    status: 'Requires Verification',
    impl: 'Not reproduced blindly; manuscript omits architecture hyperparameters and split protocol',
  },
];

export function ResearchPage() {
  const { theme } = useTheme();
  const [data, setData] = useState<EvaluationArtifacts | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetch('/research/evaluation.json', { cache: 'no-cache' })
      .then((res) => {
        if (!res.ok) throw new Error(`Evaluation artifact missing (HTTP ${res.status}).`);
        return res.json();
      })
      .then((json) => {
        if (active) setData(json as EvaluationArtifacts);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : 'Unable to load evaluation artifacts.');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const axisColor = theme === 'dark' ? '#9da89b' : '#5a655c';
  const gridColor = theme === 'dark' ? '#27322b' : '#dfd9c8';
  const primaryColor = theme === 'dark' ? '#a9b69a' : '#193c30';
  const secondaryColor = theme === 'dark' ? '#c9b07e' : '#b49a68';

  const accuracyCurveOption = useMemo<EChartsOption>(() => {
    if (!data) return {};
    return {
      tooltip: { trigger: 'axis' },
      legend: { top: 0, textStyle: { color: axisColor, fontSize: 11 } },
      grid: { left: 48, right: 16, top: 34, bottom: 32 },
      xAxis: {
        type: 'category',
        name: 'Epoch',
        nameLocation: 'middle',
        nameGap: 20,
        nameTextStyle: { color: axisColor, fontSize: 11 },
        data: data.trainingHistory.map((p) => p.epoch),
        axisLabel: { color: axisColor, fontSize: 11 },
        axisLine: { lineStyle: { color: gridColor } },
      },
      yAxis: {
        type: 'value',
        min: (v) => Math.max(0, Math.floor(v.min * 20) / 20 - 0.02),
        max: 1,
        axisLabel: { color: axisColor, fontSize: 11, formatter: (v: number) => `${(v * 100).toFixed(0)}%` },
        splitLine: { lineStyle: { color: gridColor, type: 'dashed' } },
      },
      series: [
        {
          name: 'Training accuracy',
          type: 'line',
          smooth: false,
          symbolSize: 5,
          lineStyle: { color: primaryColor, width: 2 },
          itemStyle: { color: primaryColor },
          data: data.trainingHistory.map((p) => Number(p.trainAccuracy.toFixed(4))),
        },
        {
          name: 'Validation accuracy',
          type: 'line',
          smooth: false,
          symbolSize: 5,
          lineStyle: { color: secondaryColor, width: 2 },
          itemStyle: { color: secondaryColor },
          data: data.trainingHistory.map((p) => Number(p.valAccuracy.toFixed(4))),
        },
      ],
    };
  }, [data, axisColor, gridColor, primaryColor, secondaryColor]);

  const lossCurveOption = useMemo<EChartsOption>(() => {
    if (!data) return {};
    return {
      tooltip: { trigger: 'axis' },
      legend: { top: 0, textStyle: { color: axisColor, fontSize: 11 } },
      grid: { left: 48, right: 16, top: 34, bottom: 32 },
      xAxis: {
        type: 'category',
        name: 'Epoch',
        nameLocation: 'middle',
        nameGap: 20,
        nameTextStyle: { color: axisColor, fontSize: 11 },
        data: data.trainingHistory.map((p) => p.epoch),
        axisLabel: { color: axisColor, fontSize: 11 },
        axisLine: { lineStyle: { color: gridColor } },
      },
      yAxis: {
        type: 'value',
        axisLabel: { color: axisColor, fontSize: 11 },
        splitLine: { lineStyle: { color: gridColor, type: 'dashed' } },
      },
      series: [
        {
          name: 'Training loss',
          type: 'line',
          smooth: false,
          symbolSize: 5,
          lineStyle: { color: primaryColor, width: 2 },
          itemStyle: { color: primaryColor },
          data: data.trainingHistory.map((p) => Number(p.trainLoss.toFixed(4))),
        },
        {
          name: 'Validation loss',
          type: 'line',
          smooth: false,
          symbolSize: 5,
          lineStyle: { color: secondaryColor, width: 2 },
          itemStyle: { color: secondaryColor },
          data: data.trainingHistory.map((p) => Number(p.valLoss.toFixed(4))),
        },
      ],
    };
  }, [data, axisColor, gridColor, primaryColor, secondaryColor]);

  const confusionOption = useMemo<EChartsOption>(() => {
    if (!data) return {};
    const matrix = data.metrics.confusionMatrix;
    const classes = data.metrics.classes;
    const maxVal = Math.max(1, ...matrix.flat());
    const points: Array<{
      value: [number, number, number];
      label: { color: string };
    }> = [];
    for (let r = 0; r < classes.length; r++) {
      for (let c = 0; c < classes.length; c++) {
        const val = matrix[r][c];
        const isHigh = val > maxVal * 0.45;
        points.push({
          value: [c, classes.length - 1 - r, val],
          label: {
            color:
              theme === 'dark'
                ? isHigh
                  ? '#111613'
                  : '#ede8dc'
                : isHigh
                  ? '#f5f1e5'
                  : '#202822',
          },
        });
      }
    }
    return {
      tooltip: {
        position: 'top',
        formatter: (params: unknown) => {
          const p = params as { value: [number, number, number] };
          const actual = classes[classes.length - 1 - p.value[1]];
          const pred = classes[p.value[0]];
          return `Actual: <b>${actual}</b><br/>Predicted: <b>${pred}</b><br/>Count: <b>${p.value[2]}</b>`;
        },
      },
      grid: { left: 84, right: 16, top: 14, bottom: 56 },
      xAxis: {
        type: 'category',
        data: classes,
        name: 'Predicted variety',
        nameLocation: 'middle',
        nameGap: 36,
        nameTextStyle: { color: axisColor, fontSize: 11 },
        axisLabel: { color: axisColor, fontSize: 11, fontFamily: 'IBM Plex Mono' },
      },
      yAxis: {
        type: 'category',
        data: [...classes].reverse(),
        name: 'Actual',
        nameTextStyle: { color: axisColor, fontSize: 11 },
        axisLabel: { color: axisColor, fontSize: 11, fontFamily: 'IBM Plex Mono' },
      },
      visualMap: {
        min: 0,
        max: maxVal,
        show: false,
        inRange: {
          color:
            theme === 'dark'
              ? ['#1a241e', '#2d4f3f', '#6b8e72', '#b49a68']
              : ['#f5f1e5', '#c5d1bb', '#4e7562', '#193c30'],
        },
      },
      series: [
        {
          type: 'heatmap',
          data: points,
          label: {
            show: true,
            fontFamily: 'IBM Plex Mono',
            fontSize: 12,
            color: theme === 'dark' ? '#f5f1e5' : '#141916',
          },
          itemStyle: {
            borderColor: theme === 'dark' ? '#18201b' : '#ffffff',
            borderWidth: 2,
          },
        },
      ],
    };
  }, [data, axisColor, theme]);

  const baselineOption = useMemo<EChartsOption>(() => {
    if (!data) return {};
    const rows = [...data.baselines].reverse();
    return {
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        formatter: (params: unknown) => {
          const arr = params as Array<{ name: string; value: number }>;
          const p = arr[0];
          return `<b>${p.name}</b><br/>Held-out Test Accuracy: <b>${(p.value * 100).toFixed(2)}%</b>`;
        },
      },
      grid: { left: 168, right: 48, top: 12, bottom: 28 },
      xAxis: {
        type: 'value',
        min: 0,
        max: 1,
        axisLabel: { color: axisColor, fontSize: 11, formatter: (v: number) => `${(v * 100).toFixed(0)}%` },
        splitLine: { lineStyle: { color: gridColor, type: 'dashed' } },
      },
      yAxis: {
        type: 'category',
        data: rows.map((r) => r.modelName),
        axisLabel: { color: axisColor, fontSize: 11.5 },
      },
      series: [
        {
          type: 'bar',
          barWidth: '56%',
          label: {
            show: true,
            position: 'right',
            fontFamily: 'IBM Plex Mono',
            fontSize: 11,
            color: axisColor,
            formatter: (p: unknown) => {
              const v = (p as { value: number }).value;
              return `${(v * 100).toFixed(2)}%`;
            },
          },
          data: rows.map((r) => ({
            value: r.accuracy,
            itemStyle: { color: r.type === 'cnn' ? primaryColor : secondaryColor },
          })),
        },
      ],
    };
  }, [data, axisColor, gridColor, primaryColor, secondaryColor]);

  const datasetSplitOption = useMemo<EChartsOption>(() => {
    if (!data) return {};
    return {
      tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
      legend: { top: 0, textStyle: { color: axisColor, fontSize: 11 } },
      grid: { left: 48, right: 16, top: 32, bottom: 28 },
      xAxis: {
        type: 'category',
        data: RICE_VARIETIES,
        axisLabel: { color: axisColor, fontSize: 11, fontFamily: 'IBM Plex Mono' },
      },
      yAxis: {
        type: 'value',
        axisLabel: { color: axisColor, fontSize: 11 },
        splitLine: { lineStyle: { color: gridColor, type: 'dashed' } },
      },
      series: [
        {
          name: 'Train',
          type: 'bar',
          stack: 'split',
          itemStyle: { color: primaryColor },
          data: RICE_VARIETIES.map((v) => data.datasetSummary.perClassCounts[v]?.train ?? 0),
        },
        {
          name: 'Validation',
          type: 'bar',
          stack: 'split',
          itemStyle: { color: secondaryColor },
          data: RICE_VARIETIES.map((v) => data.datasetSummary.perClassCounts[v]?.val ?? 0),
        },
        {
          name: 'Test',
          type: 'bar',
          stack: 'split',
          itemStyle: { color: theme === 'dark' ? '#6ea88b' : '#6e8261' },
          data: RICE_VARIETIES.map((v) => data.datasetSummary.perClassCounts[v]?.test ?? 0),
        },
      ],
    };
  }, [data, axisColor, gridColor, primaryColor, secondaryColor, theme]);

  return (
    <div className="gv-container py-8 md:py-10 space-y-10">
      <header className="flex flex-col md:flex-row md:items-end justify-between gap-4 border-b border-[var(--border-subtle)] pb-6">
        <div className="space-y-1.5">
          <span className="gv-eyebrow">Scientific Observatory</span>
          <h1 className="font-editorial text-[clamp(1.9rem,3.4vw,2.6rem)] font-medium m-0">
            Research &amp; Evaluation
          </h1>
          <p className="text-[14px] text-[var(--text-secondary)] max-w-[68ch] m-0">
            Every metric, matrix, and curve below is read directly from verified evaluation
            artifacts generated by our training pipeline on a stratified, zero-leakage test split.
          </p>
        </div>

        <button
          type="button"
          className="gv-btn-secondary"
          disabled={!data}
          onClick={() => data && exportResearchReportJson(data)}
        >
          <Download size={14} aria-hidden="true" />
          <span>Export evaluation report</span>
        </button>
      </header>

      {loading && (
        <p className="text-[14px] text-[var(--text-muted)]">Loading experimental evaluation artifacts…</p>
      )}

      {error && (
        <div
          role="alert"
          className="p-4 border border-[var(--status-warn)] bg-[var(--status-warn-bg)] text-[13.5px] flex items-start gap-2.5"
        >
          <AlertTriangle size={16} className="shrink-0 mt-0.5" style={{ color: 'var(--status-warn)' }} />
          <div>
            <p className="font-semibold m-0">Evaluation artifacts unavailable</p>
            <p className="m-0 text-[var(--text-secondary)]">{error}</p>
          </div>
        </div>
      )}

      {data && (
        <>
          {/* Headline Measured Metrics */}
          <section aria-label="Measured held-out test metrics" className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
            {[
              { label: 'Test Accuracy', value: formatPercent(data.metrics.accuracy, 2) },
              { label: 'Macro Precision', value: formatPercent(data.metrics.macroPrecision, 2) },
              { label: 'Macro Recall', value: formatPercent(data.metrics.macroRecall, 2) },
              { label: 'Macro F1', value: formatPercent(data.metrics.macroF1, 2) },
              { label: 'Weighted F1', value: formatPercent(data.metrics.weightedF1, 2) },
              { label: 'WebGL Latency', value: formatMs(data.latency.pythonCpuMeanMs) },
            ].map((m) => (
              <div key={m.label} className="gv-panel p-3.5 space-y-1">
                <span className="gv-eyebrow block">{m.label}</span>
                <span className="font-mono-tech text-[21px] font-medium block">{m.value}</span>
              </div>
            ))}
          </section>

          {/* Learning Curves */}
          <RevealBlock className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="gv-panel p-5 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <h2 className="font-editorial text-[20px] font-medium m-0">
                  Training &amp; Validation Accuracy
                </h2>
                <span className="font-mono-tech text-[11px] text-[var(--text-muted)]">
                  Best epoch {data.trainingConfig.bestEpoch} / {data.trainingConfig.epochsTrained}
                </span>
              </div>
              <EChartBox
                option={accuracyCurveOption}
                height={270}
                ariaLabel="Line chart comparing training and validation accuracy across epochs"
              />
            </div>

            <div className="gv-panel p-5 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <h2 className="font-editorial text-[20px] font-medium m-0">
                  Training &amp; Validation Loss
                </h2>
                <span className="font-mono-tech text-[11px] text-[var(--text-muted)]">
                  ECE {data.metrics.expectedCalibrationError.toFixed(4)} · T={data.metrics.calibratedTemperature.toFixed(3)}
                </span>
              </div>
              <EChartBox
                option={lossCurveOption}
                height={270}
                ariaLabel="Line chart comparing training and validation loss across epochs"
              />
            </div>
          </RevealBlock>

          {/* Confusion Matrix & Per-class Table */}
          <RevealBlock className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-6 gv-panel p-5 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <h2 className="font-editorial text-[20px] font-medium m-0">Confusion Matrix</h2>
                <span className="font-mono-tech text-[11px] text-[var(--text-muted)]">
                  n = {data.metrics.testSampleCount} unseen test images
                </span>
              </div>
              <EChartBox
                option={confusionOption}
                height={320}
                ariaLabel="5 by 5 confusion matrix heatmap on held-out test set"
              />
            </div>

            <div className="lg:col-span-6 gv-panel p-5 space-y-3">
              <h2 className="font-editorial text-[20px] font-medium m-0">
                Per-class evaluation metrics
              </h2>
              <div className="overflow-x-auto">
                <table className="gv-table">
                  <thead>
                    <tr>
                      <th>Variety</th>
                      <th>Precision</th>
                      <th>Recall</th>
                      <th>F1-score</th>
                      <th>Support</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.metrics.perClass.map((row) => (
                      <tr key={row.variety}>
                        <td className="font-medium">{row.variety}</td>
                        <td className="font-mono-tech">{formatPercent(row.precision, 2)}</td>
                        <td className="font-mono-tech">{formatPercent(row.recall, 2)}</td>
                        <td className="font-mono-tech">{formatPercent(row.f1, 2)}</td>
                        <td className="font-mono-tech">{row.support}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="text-[12px] text-[var(--text-muted)] m-0 pt-2 border-t border-[var(--border-subtle)]">
                Temperature scaling fitted on the validation split reduced log-loss from{' '}
                <span className="font-mono-tech">{data.metrics.rawTestLogLoss.toFixed(4)}</span> to{' '}
                <span className="font-mono-tech">{data.metrics.calibratedTestLogLoss.toFixed(4)}</span>{' '}
                (T = <span className="font-mono-tech">{data.metrics.calibratedTemperature.toFixed(3)}</span>).
              </p>
            </div>
          </RevealBlock>

          {/* Genuine Baseline Comparison & Dataset Split */}
          <section className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-7 gv-panel p-5 space-y-3">
              <div>
                <h2 className="font-editorial text-[20px] font-medium m-0">
                  Comparative Model Evaluation (Same Split)
                </h2>
                <p className="text-[12.5px] text-[var(--text-muted)] m-0 mt-1">
                  All models trained on identical {data.datasetSummary.splitCounts.train} training
                  images and evaluated on the identical {data.metrics.testSampleCount} test images.
                </p>
              </div>
              <EChartBox
                option={baselineOption}
                height={250}
                ariaLabel="Horizontal bar chart comparing GrainVision CNN against classical ML baselines"
              />
            </div>

            <div className="lg:col-span-5 gv-panel p-5 space-y-3">
              <div>
                <h2 className="font-editorial text-[20px] font-medium m-0">
                  Stratified Dataset Partition
                </h2>
                <p className="text-[12.5px] text-[var(--text-muted)] m-0 mt-1">
                  {data.datasetSummary.selectedTotal.toLocaleString()} unique images selected from{' '}
                  {data.datasetSummary.totalRawImages.toLocaleString()} raw files (zero SHA-256
                  split overlap).
                </p>
              </div>
              <EChartBox
                option={datasetSplitOption}
                height={250}
                ariaLabel="Stacked bar chart showing train, validation, and test counts per rice variety"
              />
            </div>
          </section>

          {/* Model Architecture & Training Configuration */}
          <section className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-7 gv-panel p-5 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <h2 className="font-editorial text-[20px] font-medium m-0">CNN Architecture</h2>
                <span className="font-mono-tech text-[11.5px] text-[var(--text-muted)]">
                  {data.architectureSummary.parameterCount.toLocaleString()} parameters
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="gv-table">
                  <thead>
                    <tr>
                      <th>Layer</th>
                      <th>Type</th>
                      <th>Output Shape</th>
                      <th>Parameters</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.architectureSummary.layers.map((ly) => (
                      <tr key={ly.name}>
                        <td className="font-mono-tech text-[12px]">{ly.name}</td>
                        <td>{ly.type}</td>
                        <td className="font-mono-tech text-[12px]">{ly.outputShape}</td>
                        <td className="font-mono-tech">{ly.params.toLocaleString()}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="lg:col-span-5 gv-panel p-5 space-y-4">
              <h2 className="font-editorial text-[20px] font-medium m-0">
                Training &amp; Reproducibility
              </h2>
              <dl className="grid grid-cols-2 gap-x-4 gap-y-2.5 text-[12.5px] m-0">
                <div>
                  <dt className="text-[var(--text-muted)]">Optimizer</dt>
                  <dd className="m-0 font-mono-tech">{data.trainingConfig.optimizer}</dd>
                </div>
                <div>
                  <dt className="text-[var(--text-muted)]">Initial LR</dt>
                  <dd className="m-0 font-mono-tech">{data.trainingConfig.initialLearningRate}</dd>
                </div>
                <div>
                  <dt className="text-[var(--text-muted)]">Batch size</dt>
                  <dd className="m-0 font-mono-tech">{data.trainingConfig.batchSize}</dd>
                </div>
                <div>
                  <dt className="text-[var(--text-muted)]">Random seed</dt>
                  <dd className="m-0 font-mono-tech">{data.trainingConfig.seed}</dd>
                </div>
                <div>
                  <dt className="text-[var(--text-muted)]">Python / TF</dt>
                  <dd className="m-0 font-mono-tech">
                    {data.reproducibility.pythonVersion} / {data.reproducibility.tensorflowVersion}
                  </dd>
                </div>
                <div>
                  <dt className="text-[var(--text-muted)]">WebGL p95 latency</dt>
                  <dd className="m-0 font-mono-tech">{formatMs(data.latency.pythonCpuP95Ms)}</dd>
                </div>
              </dl>
              <div className="space-y-1 border-t border-[var(--border-subtle)] pt-3">
                <span className="gv-eyebrow block">Weights SHA-256</span>
                <code className="block text-[11px] break-all text-[var(--text-secondary)] bg-[var(--bg-surface-subtle)] p-2 border border-[var(--border-subtle)]">
                  {data.reproducibility.weightsSha256}
                </code>
              </div>
              <div className="space-y-1">
                <span className="gv-eyebrow block">Reproduction command</span>
                <code className="block text-[11px] break-all text-[var(--text-secondary)] bg-[var(--bg-surface-subtle)] p-2 border border-[var(--border-subtle)]">
                  {data.reproducibility.command}
                </code>
              </div>
            </div>
          </section>

          {/* Research Traceability Matrix */}
          <section className="gv-panel p-5 space-y-3">
            <h2 className="font-editorial text-[20px] font-medium m-0">
              Manuscript-to-Implementation Traceability Matrix
            </h2>
            <p className="text-[13px] text-[var(--text-muted)] m-0">
              Distinguishes features explicitly described in the attached manuscript, engineering
              improvements introduced for production quality, and manuscript claims requiring
              independent verification.
            </p>
            <div className="overflow-x-auto">
              <table className="gv-table">
                <thead>
                  <tr>
                    <th>Requirement</th>
                    <th>Manuscript Ref.</th>
                    <th>Category</th>
                    <th>Implementation Status</th>
                  </tr>
                </thead>
                <tbody>
                  {TRACEABILITY_MATRIX.map((row) => (
                    <tr key={row.req}>
                      <td className="font-medium">{row.req}</td>
                      <td className="font-mono-tech text-[12px] text-[var(--text-muted)]">
                        {row.source}
                      </td>
                      <td>
                        <StatusIndicator
                          tone={
                            row.status === 'Verified'
                              ? 'ok'
                              : row.status === 'Improvement'
                                ? 'info'
                                : 'warn'
                          }
                          label={row.status}
                        />
                      </td>
                      <td className="text-[13px] text-[var(--text-secondary)]">{row.impl}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* Limitations & Dataset Provenance */}
          <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="gv-panel p-5 space-y-2.5">
              <h2 className="font-editorial text-[20px] font-medium m-0">
                Experimental limitations
              </h2>
              <ul className="pl-5 space-y-1.5 text-[13.5px] text-[var(--text-secondary)] m-0">
                {data.limitations.map((lim) => (
                  <li key={lim}>{lim}</li>
                ))}
              </ul>
            </div>

            <div className="gv-panel p-5 space-y-2.5">
              <h2 className="font-editorial text-[20px] font-medium m-0">
                Dataset provenance &amp; exclusions
              </h2>
              <p className="text-[13.5px] text-[var(--text-secondary)] m-0">
                <strong>Source:</strong> {data.datasetSummary.name} ({data.datasetSummary.source}).
              </p>
              <p className="text-[13px] text-[var(--text-muted)] m-0">
                {data.datasetSummary.licenseNote}
              </p>
              <ul className="pl-5 space-y-1 text-[13px] text-[var(--text-secondary)] m-0 pt-1">
                {data.datasetSummary.exclusionNotes.map((note) => (
                  <li key={note}>{note}</li>
                ))}
              </ul>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
