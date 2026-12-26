import { Compass } from "lucide-react";
import { Link, useLocation } from "react-router";

export default function NotFound() {
  const { pathname } = useLocation();
  return (
    <div className="flex min-h-[50vh] items-center justify-center p-6">
      <div className="max-w-md text-center">
        <Compass className="mx-auto mb-3 size-7 text-ink-3" aria-hidden />
        <h1 className="text-lg font-semibold text-ink">Page not found</h1>
        <p className="mt-1 text-[13px] text-ink-2">
          Nothing lives at <code className="font-mono text-[12px]">{pathname}</code>.
        </p>
        <div className="mt-4 flex justify-center gap-2">
          <Link to="/app" className="rounded-md bg-accent px-3 py-2 text-[13px] font-medium text-on-accent">
            Open the overview
          </Link>
          <Link to="/" className="rounded-md px-3 py-2 text-[13px] font-medium text-ink-2 ring-1 ring-line-strong">
            Landing page
          </Link>
        </div>
      </div>
    </div>
  );
}
