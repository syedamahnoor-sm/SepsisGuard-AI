import { Moon, Sun } from "lucide-react";

import { usePrefs, useResolvedTheme } from "../../lib/prefs";

/** Light/dark switch shared by the landing page and the app shell. */
export function ThemeToggle({ className = "" }: { className?: string }) {
  const { setPrefs } = usePrefs();
  const theme = useResolvedTheme();
  const next = theme === "dark" ? "light" : "dark";
  return (
    <button
      type="button"
      onClick={() => setPrefs({ theme: next })}
      className={`inline-flex size-9 items-center justify-center rounded-md text-ink-2 hover:bg-hover hover:text-ink ${className}`}
      aria-label={`Switch to ${next} theme`}
      data-testid="theme-toggle"
    >
      {theme === "dark" ? <Sun className="size-[18px]" aria-hidden /> : <Moon className="size-[18px]" aria-hidden />}
    </button>
  );
}
