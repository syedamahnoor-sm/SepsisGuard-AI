import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useState, type ReactNode } from "react";
import { RouterProvider } from "react-router";

import { shouldRetry } from "./api/client";
import { ToastProvider } from "./components/ui/overlay";
import { PrefsProvider } from "./lib/prefs";
import { createAppRouter } from "./router";

export function makeQueryClient() {
  return new QueryClient({
    defaultOptions: {
      queries: {
        retry: shouldRetry,
        retryDelay: (n) => Math.min(1_000 * 2 ** n, 5_000),
        staleTime: 5_000,
        refetchOnWindowFocus: true,
        refetchIntervalInBackground: false,
      },
      mutations: { retry: false },
    },
  });
}

export function Providers({ children, client }: { children: ReactNode; client?: QueryClient }) {
  const [qc] = useState(() => client ?? makeQueryClient());
  return (
    <QueryClientProvider client={qc}>
      <PrefsProvider>
        <ToastProvider>{children}</ToastProvider>
      </PrefsProvider>
    </QueryClientProvider>
  );
}

export function App() {
  const [router] = useState(() => createAppRouter());
  return (
    <Providers>
      <RouterProvider router={router} />
    </Providers>
  );
}
