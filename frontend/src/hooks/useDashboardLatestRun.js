/**
 * Loads /data/index.json and resolves the latest exported run JSON once.
 * Used by both the global HonestyBanner and Recorded Mode in PlaygroundPage.
 */
import { useEffect, useState } from "react";
import { fetchDashboardIndex, fetchDashboardRun } from "../api/client";

export function useLatestRecordedRun() {
  const [state, setState] = useState({
    loading: true,
    error: null,
    index: null,
    latestRun: null,
  });

  useEffect(() => {
    const controller = new AbortController();

    async function load() {
      try {
        const indexData = await fetchDashboardIndex(controller.signal);
        const runs = Array.isArray(indexData?.runs) ? [...indexData.runs] : [];
        if (runs.length === 0) {
          setState({ loading: false, error: null, index: indexData, latestRun: null });
          return;
        }
        // Pick the latest run strictly by ISO timestamp (falling back to array order).
        runs.sort((a, b) => String(b.date || "").localeCompare(String(a.date || "")));
        const newestEntry = runs[0];
        const runData = await fetchDashboardRun(newestEntry.file, controller.signal);
        setState({ loading: false, error: null, index: indexData, latestRun: runData });
      } catch (err) {
        if (err?.name === "AbortError") return;
        setState({
          loading: false,
          error: err?.message || "Failed to load exported dashboard data.",
          index: null,
          latestRun: null,
        });
      }
    }

    load();
    return () => controller.abort();
  }, []);

  return state;
}
