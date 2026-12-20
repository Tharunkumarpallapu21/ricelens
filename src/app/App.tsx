import { Suspense, lazy } from 'react';
import { BrowserRouter, Navigate, Route, Routes, useLocation } from 'react-router-dom';
import { AnimatePresence, MotionConfig, motion } from 'motion/react';
import { ThemeProvider } from '@/app/ThemeContext';
import { AppShell } from '@/components/AppShell';
import { BrandIntro } from '@/components/BrandIntro';
import { InferenceErrorBoundary } from '@/components/InferenceErrorBoundary';
import { HomePage } from '@/pages/HomePage';
import { MOTION_EASE } from '@/utils/motion';

const LiveCameraPage = lazy(() =>
  import('@/pages/LiveCameraPage').then((m) => ({ default: m.LiveCameraPage })),
);
const InspectPage = lazy(() =>
  import('@/pages/InspectPage').then((m) => ({ default: m.InspectPage })),
);
const VarietiesPage = lazy(() =>
  import('@/pages/VarietiesPage').then((m) => ({ default: m.VarietiesPage })),
);
const HistoryPage = lazy(() =>
  import('@/pages/HistoryPage').then((m) => ({ default: m.HistoryPage })),
);

function PageLoadingFallback() {
  return (
    <div
      className="gv-container py-12 space-y-4"
      role="status"
      aria-busy="true"
      aria-label="Loading workspace"
    >
      <div className="h-8 w-44 rounded-lg bg-[var(--border-subtle)] animate-pulse" />
      <div className="h-64 w-full rounded-2xl bg-[var(--border-subtle)]/70 animate-pulse" />
    </div>
  );
}

function AnimatedRoutes() {
  const location = useLocation();
  return (
    <AnimatePresence mode="wait" initial={false}>
      <motion.div
        key={location.pathname}
        initial={{ opacity: 0, y: 6 }}
        animate={{ opacity: 1, y: 0 }}
        exit={{ opacity: 0, y: -4 }}
        transition={{ duration: 0.24, ease: MOTION_EASE.editorial }}
        className="flex-1 flex flex-col"
      >
        <Suspense fallback={<PageLoadingFallback />}>
          <Routes location={location}>
            <Route path="/" element={<HomePage />} />
            <Route
              path="/camera"
              element={
                <InferenceErrorBoundary scope="Live camera">
                  <LiveCameraPage />
                </InferenceErrorBoundary>
              }
            />
            <Route
              path="/inspect"
              element={
                <InferenceErrorBoundary scope="Photo inspection">
                  <InspectPage />
                </InferenceErrorBoundary>
              }
            />
            <Route
              path="/identify"
              element={
                <InferenceErrorBoundary scope="Photo inspection">
                  <InspectPage />
                </InferenceErrorBoundary>
              }
            />
            <Route path="/varieties" element={<VarietiesPage />} />
            <Route path="/atlas" element={<VarietiesPage />} />
            <Route path="/history" element={<HistoryPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Suspense>
      </motion.div>
    </AnimatePresence>
  );
}

export function App() {
  return (
    <MotionConfig reducedMotion="user">
      <ThemeProvider>
        <BrowserRouter>
          <BrandIntro />
          <AppShell>
            <AnimatedRoutes />
          </AppShell>
        </BrowserRouter>
      </ThemeProvider>
    </MotionConfig>
  );
}
