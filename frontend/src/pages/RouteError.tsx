import { AlertTriangle } from "lucide-react";
import { isRouteErrorResponse, Link, useRouteError } from "react-router";

/** Last-resort error boundary for a route: no stack traces are shown. */
export function RouteError() {
  const err = useRouteError();
  const message = isRouteErrorResponse(err) ? `${err.status} ${err.statusText}` : "The page failed to render.";
  return (
    <div className="flex min-h-[60vh] items-center justify-center p-6">
      <div role="alert" className="max-w-md rounded-lg border border-line bg-surface p-6 text-center">
        <AlertTriangle className="mx-auto mb-3 size-6 text-risk-moderate" aria-hidden />
        <h1 className="text-base font-semibold text-ink">Something went wrong</h1>
        <p className="mt-1 text-[13px] text-ink-2">{message} Reload the page or return to the overview.</p>
        <div className="mt-4 flex justify-center gap-2">
          <Link to="/app" className="rounded-md bg-accent px-3 py-2 text-[13px] font-medium text-on-accent">
            Go to overview
          </Link>
          <button type="button" onClick={() => window.location.reload()} className="rounded-md px-3 py-2 text-[13px] font-medium text-ink-2 ring-1 ring-line-strong">
            Reload
          </button>
        </div>
      </div>
    </div>
  );
}
