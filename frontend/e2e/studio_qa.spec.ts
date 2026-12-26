import { test, expect } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";

const VIEWPORTS = [
  { name: "desktop", width: 1440, height: 900 },
  { name: "tablet", width: 1024, height: 768 },
  { name: "mobile", width: 390, height: 844 },
];

const NAV_VIEWS = [
  { label: "Overview", slug: "overview" },
  { label: "Practice Studio", slug: "studio" },
  { label: "Performance Review", slug: "review" },
  { label: "Reference Library", slug: "library" },
  { label: "Sessions & Progress", slug: "sessions" },
];

test.describe("AiDance Enterprise UI & Accessibility Audit", () => {
  test("never calls getUserMedia automatically on initial page load", async ({ page }) => {
    await page.addInitScript(() => {
      if (navigator.mediaDevices) {
        const orig = navigator.mediaDevices.getUserMedia?.bind(navigator.mediaDevices);
        navigator.mediaDevices.getUserMedia = (...args: Parameters<MediaDevices["getUserMedia"]>) => {
          (window as unknown as { __camRequested: boolean }).__camRequested = true;
          return orig ? orig(...args) : Promise.reject(new Error("Blocked in test"));
        };
      }
    });

    await page.goto("/", { waitUntil: "networkidle" });
    const cameraRequested = await page.evaluate(() =>
      Boolean((window as unknown as { __camRequested?: boolean }).__camRequested)
    );
    expect(cameraRequested).toBe(false);
  });

  for (const vp of VIEWPORTS) {
    test(`visual, overflow, console, and WCAG AA audit at ${vp.name} (${vp.width}x${vp.height})`, async ({
      page,
    }) => {
      const consoleErrors: string[] = [];
      const pageErrors: string[] = [];
      page.on("console", (msg) => {
        if (msg.type() === "error") consoleErrors.push(msg.text());
      });
      page.on("pageerror", (err) => pageErrors.push(err.message));

      await page.setViewportSize({ width: vp.width, height: vp.height });
      await page.goto("/", { waitUntil: "networkidle" });

      const hasOverflow = await page.evaluate(
        () => document.documentElement.scrollWidth > window.innerWidth + 1
      );
      expect(hasOverflow, `Horizontal overflow on initial load at ${vp.name}`).toBe(false);

      await page.screenshot({ path: `e2e/screenshots/${vp.name}_initial.png`, fullPage: true });

      const axeResults = await new AxeBuilder({ page })
        .withTags(["wcag2a", "wcag2aa"])
        .analyze();

      const severe = axeResults.violations.filter(
        (v) => v.impact === "critical" || v.impact === "serious"
      );
      expect(
        severe,
        `Axe WCAG violations at ${vp.name}: ${JSON.stringify(severe.map((s) => ({ id: s.id, impact: s.impact, nodes: s.nodes.length })))}`
      ).toEqual([]);

      // Navigate across all 5 studio views if authenticated / accessible
      for (const view of NAV_VIEWS) {
        const navBtn = page.getByRole("button", { name: new RegExp(view.label, "i") }).first();
        if (await navBtn.isVisible().catch(() => false)) {
          await navBtn.click();
          await page.waitForTimeout(250);
          const viewOverflow = await page.evaluate(
            () => document.documentElement.scrollWidth > window.innerWidth + 1
          );
          expect(viewOverflow, `Horizontal overflow on ${view.label} at ${vp.name}`).toBe(false);
          await page.screenshot({
            path: `e2e/screenshots/${vp.name}_${view.slug}.png`,
            fullPage: true,
          });
        }
      }

      // Filter expected network 401/failed-to-fetch when backend is not running in standalone UI CI
      const unexpectedConsoleErrors = consoleErrors.filter(
        (msg) => !msg.includes("localhost:8000") && !msg.includes("ERR_CONNECTION_REFUSED")
      );
      expect(pageErrors, `Uncaught page errors at ${vp.name}`).toEqual([]);
      expect(unexpectedConsoleErrors, `Console errors at ${vp.name}`).toEqual([]);
    });
  }
});
