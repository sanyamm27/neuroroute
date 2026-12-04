/**
 * Root NeuroRoute React application defining routes, lazy-loaded Dashboard,
 * shared backend health state, and an ErrorBoundary around route content.
 */
import { Suspense, lazy, useCallback, useEffect, useState } from "react";
import { Route, Routes } from "react-router-dom";
import { fetchHealth } from "./api/client";
import ErrorBoundary from "./components/ErrorBoundary";
import Layout from "./components/Layout";
import { TableSkeleton } from "./components/LoadingSkeleton";
import { useLatestRecordedRun } from "./hooks/useDashboardLatestRun";
import AboutPage from "./pages/AboutPage";
import ComparePage from "./pages/ComparePage";
import PlaygroundPage from "./pages/PlaygroundPage";
import TracesPage from "./pages/TracesPage";

// Lazy-load DashboardPage so Recharts is split out of the initial entry bundle.
const DashboardPage = lazy(() => import("./pages/DashboardPage"));

export default function App() {
  const [healthStatus, setHealthStatus] = useState("checking"); // "checking" | "online" | "offline"
  const latestRunState = useLatestRecordedRun();

  const checkHealth = useCallback(async () => {
    setHealthStatus("checking");
    const controller = new AbortController();
    try {
      const data = await fetchHealth(controller.signal);
      setHealthStatus(data?.status === "ok" ? "online" : "offline");
    } catch {
      setHealthStatus("offline");
    }
  }, []);

  useEffect(() => {
    checkHealth();
  }, [checkHealth]);

  const handleHealthLost = useCallback(() => {
    setHealthStatus("offline");
  }, []);

  return (
    <ErrorBoundary>
      <Routes>
        <Route
          element={
            <Layout
              healthStatus={healthStatus}
              onRefreshHealth={checkHealth}
              latestRunState={latestRunState}
            />
          }
        >
          <Route
            path="/"
            element={
              <PlaygroundPage
                healthStatus={healthStatus}
                onHealthLost={handleHealthLost}
                latestRunState={latestRunState}
              />
            }
          />
          <Route
            path="/compare"
            element={
              <ComparePage
                healthStatus={healthStatus}
                onHealthLost={handleHealthLost}
              />
            }
          />
          <Route
            path="/dashboard"
            element={
              <Suspense fallback={<TableSkeleton rows={6} columns={4} />}>
                <DashboardPage />
              </Suspense>
            }
          />
          <Route
            path="/traces"
            element={<TracesPage latestRunState={latestRunState} />}
          />
          <Route path="/about" element={<AboutPage />} />
        </Route>
      </Routes>
    </ErrorBoundary>
  );
}
