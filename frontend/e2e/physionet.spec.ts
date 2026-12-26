import type { components } from "../src/api/schema";

import { expect, test } from "./fixtures";

test("PhysioNet held-out results agree with the aggregate API", async ({ page, request }) => {
  const response = await request.get("/api/v1/research/physionet");
  expect(response.ok()).toBe(true);
  const summary: components["schemas"]["PhysioNetSummary"] = await response.json();
  expect(summary.validation).toHaveLength(7);
  expect(summary.test).toBeTruthy();
  await page.goto("/app/models#physionet");
  const panel = page.locator("#physionet");
  await expect(panel.getByText(`Held-out test · ${summary.selected_model}`)).toBeVisible();
  await expect(panel.getByRole("rowheader", { name: "XGBoost" })).toBeVisible();
  await expect(panel).toContainText(`AUROC ${summary.test!.auroc.toFixed(3)}`);

  const models = await (await request.get("/api/v1/models")).json();
  expect(models.items.every((item: { model_id: string }) => item.model_id.endsWith("-demo"))).toBe(true);
});
