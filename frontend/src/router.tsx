import { lazy, Suspense, type ComponentType } from "react";
import { createBrowserRouter, createMemoryRouter, type RouteObject } from "react-router";

import { AppShell } from "./components/layout/AppShell";
import { Skeleton } from "./components/ui/primitives";
import { RouteError } from "./pages/RouteError";

const page = (load: () => Promise<{ default: ComponentType }>) => {
  const C = lazy(load);
  return (
    <Suspense
      fallback={
        <div className="space-y-3" aria-busy="true">
          <Skeleton className="h-7 w-64" />
          <Skeleton className="h-28" />
          <Skeleton className="h-64" />
        </div>
      }
    >
      <C />
    </Suspense>
  );
};

export const routes: RouteObject[] = [
  { path: "/", element: page(() => import("./pages/Landing")), errorElement: <RouteError /> },
  {
    path: "/app",
    element: <AppShell />,
    errorElement: <RouteError />,
    children: [
      { index: true, element: page(() => import("./pages/Dashboard")) },
      { path: "monitoring", element: page(() => import("./pages/Monitoring")) },
      { path: "alerts", element: page(() => import("./pages/Alerts")) },
      { path: "patients", element: page(() => import("./pages/Patients")) },
      { path: "patients/:patientId", element: page(() => import("./pages/PatientDetail")) },
      { path: "predict", element: page(() => import("./pages/Predict")) },
      { path: "explain", element: page(() => import("./pages/Explain")) },
      { path: "models", element: page(() => import("./pages/Models")) },
      { path: "unsupervised", element: page(() => import("./pages/Unsupervised")) },
      { path: "anomalies", element: page(() => import("./pages/Anomalies")) },
      { path: "nlp", element: page(() => import("./pages/Nlp")) },
      { path: "methodology", element: page(() => import("./pages/Methodology")) },
      { path: "settings", element: page(() => import("./pages/Settings")) },
      { path: "about", element: page(() => import("./pages/About")) },
      { path: "*", element: page(() => import("./pages/NotFound")) },
    ],
  },
  { path: "*", element: page(() => import("./pages/NotFound")) },
];

export const createAppRouter = () => createBrowserRouter(routes);
export const createTestRouter = (initial: string) => createMemoryRouter(routes, { initialEntries: [initial] });
