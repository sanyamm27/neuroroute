/**
 * Shared responsive shell: navigation bar, theme toggle, backend health status badge,
 * route-level document.title, global HonestyBanner, and page outlet.
 */
import { useEffect, useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import { API_BASE } from "../api/client";
import HonestyBanner from "./HonestyBanner";

const NAV_ITEMS = [
  { to: "/", label: "Playground", end: true, title: "Playground" },
  { to: "/compare", label: "Compare", title: "Compare" },
  { to: "/dashboard", label: "Dashboard", title: "Dashboard" },
  { to: "/traces", label: "Traces", title: "Traces" },
  { to: "/about", label: "About", title: "About" },
];

const THEME_STORAGE_KEY = "neuroroute-theme";

function readInitialTheme() {
  try {
    const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
    return saved === "light" ? "light" : "dark";
  } catch {
    return "dark";
  }
}

export default function Layout({
  healthStatus,
  onRefreshHealth,
  latestRunState,
}) {
  const location = useLocation();
  const [theme, setTheme] = useState(readInitialTheme);

  // Sync HTML root class and persist preference cleanly across reloads.
  useEffect(() => {
    const root = document.documentElement;
    if (theme === "light") {
      root.classList.remove("dark");
      root.classList.add("theme-light");
    } else {
      root.classList.remove("theme-light");
      root.classList.add("dark");
    }
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // Ignore storage failures in restricted browser modes.
    }
  }, [theme]);

  // Update browser tab title dynamically on navigation.
  useEffect(() => {
    const matched = NAV_ITEMS.find((item) =>
      item.end ? location.pathname === item.to : location.pathname.startsWith(item.to)
    );
    document.title = matched ? `${matched.title} | NeuroRoute` : "NeuroRoute";
  }, [location.pathname]);

  const statusStyles = {
    online: "border-emerald-500/40 bg-emerald-950/60 text-emerald-300",
    offline: "border-rose-500/40 bg-rose-950/60 text-rose-300",
    checking: "border-slate-700 bg-slate-900 text-slate-300",
  }[healthStatus] || "border-slate-700 bg-slate-900 text-slate-300";

  const dotColor = {
    online: "bg-emerald-400",
    offline: "bg-rose-400",
    checking: "bg-amber-400 animate-pulse",
  }[healthStatus] || "bg-slate-400";

  const statusLabel = {
    online: "Backend Online",
    offline: "Backend Offline",
    checking: "Checking Backend...",
  }[healthStatus] || "Unknown";

  const nextTheme = theme === "dark" ? "light" : "dark";

  return (
    <div className="flex min-h-screen flex-col bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/90 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-sky-500/15 text-sm font-bold text-sky-400 ring-1 ring-sky-500/40">
              NR
            </div>
            <div>
              <div className="text-base font-semibold tracking-tight text-white">
                NeuroRoute
              </div>
              <div className="text-xs text-slate-400">
                Adaptive AI Inference Routing
              </div>
            </div>
          </div>

          <nav
            aria-label="Main navigation"
            className="order-3 flex w-full flex-wrap items-center gap-1 border-t border-slate-800/80 pt-2 sm:order-2 sm:w-auto sm:border-t-0 sm:pt-0"
          >
            {NAV_ITEMS.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.end}
                className={({ isActive }) =>
                  `rounded-lg px-2.5 py-1.5 text-xs font-medium transition sm:px-3 sm:text-sm ${
                    isActive
                      ? "bg-sky-500/20 text-sky-300 ring-1 ring-sky-500/40"
                      : "text-slate-300 hover:bg-slate-800 hover:text-white"
                  }`
                }
              >
                {item.label}
              </NavLink>
            ))}
          </nav>

          <div className="order-2 flex items-center gap-2 sm:order-3">
            <button
              type="button"
              onClick={() => setTheme(nextTheme)}
              aria-label={`Switch to ${nextTheme} theme`}
              data-testid="theme-toggle-button"
              className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs font-medium text-slate-200 transition hover:bg-slate-800"
              title={`Switch to ${nextTheme} mode`}
            >
              <span aria-hidden="true">{theme === "dark" ? "Light" : "Dark"}</span>
              <span className="sr-only">
                {theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
              </span>
            </button>

            <button
              type="button"
              onClick={onRefreshHealth}
              title={`Backend API: ${API_BASE} (click to re-check GET /health)`}
              data-testid="backend-status-badge"
              className={`inline-flex items-center gap-2 rounded-full border px-2.5 py-1 text-xs font-medium transition hover:brightness-110 sm:px-3 ${statusStyles}`}
            >
              <span className={`h-2 w-2 rounded-full ${dotColor}`} />
              <span className="whitespace-nowrap">{statusLabel}</span>
            </button>
          </div>
        </div>
      </header>

      <HonestyBanner
        latestRun={latestRunState.latestRun}
        loading={latestRunState.loading}
        error={latestRunState.error}
      />

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 sm:px-6">
        <Outlet />
      </main>
    </div>
  );
}
