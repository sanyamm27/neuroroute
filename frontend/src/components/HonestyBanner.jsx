/**
 * Global Honesty Banner displayed on every page.
 * Derives model uniformity, model name, and pricing status strictly from the
 * exported run JSON metadata rather than hardcoding model strings.
 */

export default function HonestyBanner({ latestRun, loading, error }) {
  if (loading) {
    return (
      <div className="border-b border-amber-500/20 bg-amber-950/30 px-4 py-2 text-xs text-amber-200/80">
        Loading exported model provenance...
      </div>
    );
  }

  if (error || !latestRun?.meta) {
    return (
      <div className="border-b border-slate-800 bg-slate-900/70 px-4 py-2 text-xs text-slate-400">
        Exported run metadata unavailable{error ? ` (${error})` : ""}. Live results reflect active backend `.env` settings.
      </div>
    );
  }

  const { meta } = latestRun;
  const roleModels = Object.entries(meta.models || {}).filter(([, m]) => Boolean(m));
  const uniqueModels = [...new Set(roleModels.map(([, m]) => String(m)))];
  const sameModel = Boolean(meta.same_model_all_roles);

  let bannerMessage = null;
  if (sameModel && uniqueModels.length === 1) {
    bannerMessage = `All model roles use the same local model (${uniqueModels[0]}); results compare pipelines, not model sizes`;
  } else if (roleModels.length > 0) {
    const summary = roleModels.map(([role, model]) => `${role}: ${model}`).join(", ");
    bannerMessage = `Configured role models (${meta.run_tag}): ${summary}`;
  } else {
    bannerMessage = `Run metadata (${meta.run_tag || "unknown"}): model mapping not recorded`;
  }

  return (
    <div
      role="status"
      data-testid="honesty-banner"
      className="border-b border-amber-500/30 bg-amber-950/40 px-4 py-2 text-xs text-amber-100"
    >
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="inline-flex rounded bg-amber-500/20 px-1.5 py-0.5 font-semibold uppercase tracking-wide text-amber-300">
            Disclosure
          </span>
          <span>{bannerMessage}</span>
        </div>
        <div className="flex items-center gap-3 text-amber-200/80">
          <span>
            Latest export: <strong className="text-amber-100">{meta.run_tag}</strong> ({meta.split})
          </span>
          {meta.cost_status === "unavailable" && (
            <span className="rounded border border-amber-500/30 px-1.5 py-0.5 text-[11px]">
              Monetary cost unavailable (placeholder pricing)
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
