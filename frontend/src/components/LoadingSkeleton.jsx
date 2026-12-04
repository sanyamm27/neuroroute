/**
 * Reusable accessible loading skeletons for async tables, panels, and route chunks.
 */

export function TableSkeleton({ rows = 5, columns = 5 }) {
  return (
    <div
      role="status"
      aria-label="Loading table data"
      className="animate-pulse space-y-2 rounded-xl border border-slate-800 bg-slate-900/70 p-4"
    >
      <div className="h-4 w-48 rounded bg-slate-800" />
      <div className="space-y-2 pt-2">
        {Array.from({ length: rows }).map((_, rowIdx) => (
          <div key={rowIdx} className="grid gap-3" style={{ gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` }}>
            {Array.from({ length: columns }).map((__, colIdx) => (
              <div key={colIdx} className="h-3.5 rounded bg-slate-800" />
            ))}
          </div>
        ))}
      </div>
      <span className="sr-only">Loading...</span>
    </div>
  );
}

export function DetailSkeleton() {
  return (
    <div
      role="status"
      aria-label="Loading details"
      className="animate-pulse space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="h-5 w-64 rounded bg-slate-800" />
        <div className="h-5 w-24 rounded-full bg-slate-800" />
      </div>
      <div className="h-16 rounded-lg bg-slate-800" />
      <div className="grid gap-3 sm:grid-cols-3">
        <div className="h-20 rounded-lg bg-slate-800" />
        <div className="h-20 rounded-lg bg-slate-800" />
        <div className="h-20 rounded-lg bg-slate-800" />
      </div>
      <span className="sr-only">Loading trace detail...</span>
    </div>
  );
}
