/** 16 mobile navigation at 390 px. */
import { expect, settle, SHOTS, test } from "./fixtures";

test("16 mobile navigation drawer", async ({ page }) => {
  await page.goto("/app");
  await settle(page);
  await expect(page.getByRole("complementary", { name: "Sidebar" })).toBeHidden();
  await page.screenshot({ path: `${SHOTS}/mobile-390-dashboard.png`, fullPage: true });
  await page.getByTestId("mobile-nav-button").click();
  const nav = page.getByRole("dialog", { name: "Navigation" });
  await expect(nav).toBeVisible();
  await page.screenshot({ path: `${SHOTS}/mobile-390-navigation.png` });
  await nav.getByRole("link", { name: "Alerts" }).click();
  await expect(nav).toBeHidden();
  await expect(page).toHaveURL(/\/app\/alerts/);
  await expect(page.getByRole("heading", { level: 1, name: "Alerts" })).toBeVisible();
  await page.keyboard.press("Tab");
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  expect(overflow).toBeLessThanOrEqual(0);
});

for (const path of ["/", "/app/monitoring", "/app/predict", "/app/models", "/app/nlp"]) {
  test(`mobile layout ${path}`, async ({ page }) => {
    await page.goto(path);
    await expect(page.getByRole("heading", { level: 1 })).toBeVisible();
    await settle(page);
    if (path === "/app/monitoring") {
      // Wide content (patient table, charts) only appears with a session; regression for a 338 px overflow.
      await page.getByTestId("new-session").click();
      await page.getByTestId("create-session").click();
      await page.getByTestId("sim-step").click();
      await settle(page);
      await page.getByRole("row", { name: /Show SYN-/ }).first().click();
      await expect(page.getByTestId("patient-panel")).toBeVisible();
      await settle(page);
    }
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(overflow).toBeLessThanOrEqual(0);
    await page.screenshot({ path: `${SHOTS}/mobile-390${path === "/" ? "-landing" : path.replace("/app/", "-")}.png`, fullPage: true });
  });
}
