/**
 * React ErrorBoundary catching uncaught rendering errors inside route views
 * without taking down the navigation bar or HonestyBanner.
 */
import { Component } from "react";

export default class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { error: null };
  }

  static getDerivedStateFromError(error) {
    return { error };
  }

  componentDidCatch(error, errorInfo) {
    // Log diagnostic details for developer inspection without swallowing the error.
    console.error("NeuroRoute UI ErrorBoundary caught:", error, errorInfo);
  }

  handleReset = () => {
    this.setState({ error: null });
  };

  render() {
    if (this.state.error) {
      return (
        <section
          role="alert"
          className="rounded-xl border border-rose-500/40 bg-rose-950/40 p-6 text-sm text-rose-100"
        >
          <h2 className="text-base font-semibold text-rose-200">
            Something went wrong while rendering this view
          </h2>
          <p className="mt-2 font-mono text-xs text-rose-200">
            {this.state.error?.message || "Unexpected rendering error"}
          </p>
          <div className="mt-4 flex flex-wrap gap-2">
            <button
              type="button"
              onClick={this.handleReset}
              className="rounded-lg bg-sky-500 px-3 py-1.5 text-xs font-semibold text-white hover:bg-sky-400"
            >
              Try Again
            </button>
            <button
              type="button"
              onClick={() => window.location.reload()}
              className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
            >
              Reload Page
            </button>
          </div>
        </section>
      );
    }

    return this.props.children;
  }
}
