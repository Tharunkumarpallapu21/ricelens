import path from 'node:path';
import AxeBuilder from '@axe-core/playwright';
import { expect, test } from '@playwright/test';

const BASMATI_SAMPLE = path.resolve(process.cwd(), 'public/images/samples/basmati-test-1.jpg');

function formatAxeViolations(
  violations: Awaited<ReturnType<AxeBuilder['analyze']>>['violations'],
): string {
  return violations
    .map(
      (v) =>
        `[${v.id}] (${v.impact ?? 'unknown'}) ${v.help} -> ${v.nodes
          .map((n) => n.target.join(' '))
          .join(', ')}`,
    )
    .join('\n');
}

test.describe('RiceLens E2E & Accessibility QA Suite', () => {
  test('renders 5-chapter storytelling homepage without console errors, overflow, or WCAG violations', async ({
    page,
  }) => {
    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];

    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    });
    page.on('pageerror', (err) => pageErrors.push(err.message));

    await page.goto('/', { waitUntil: 'networkidle' });

    await expect(page.getByRole('heading', { name: 'It begins with a grain.' })).toBeVisible();
    await expect(page.getByRole('heading', { name: 'Look closer.' })).toBeAttached();
    await expect(page.getByRole('heading', { name: 'Every grain has an identity.' })).toBeAttached();
    await expect(page.getByRole('heading', { name: 'See beyond the surface.' })).toBeAttached();
    await expect(page.getByRole('heading', { name: 'Point. Scan. Identify.' })).toBeAttached();

    // Verify immediate scanner access above the fold
    await expect(page.locator('#main-content').getByRole('link', { name: 'Live camera' }).first()).toBeVisible();
    await expect(page.locator('#main-content').getByRole('link', { name: 'Upload photo' }).first()).toBeVisible();

    // Verify interactive five-variety tab switching
    const arborioTab = page.getByRole('tab', { name: 'Arborio' });
    await arborioTab.scrollIntoViewIfNeeded();
    await arborioTab.click();
    await expect(arborioTab).toHaveAttribute('aria-selected', 'true');

    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth - window.innerWidth,
    );
    expect(overflow).toBeLessThanOrEqual(0);

    const axe = await new AxeBuilder({ page })
      .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
      .analyze();
    expect(axe.violations, formatAxeViolations(axe.violations)).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  test('displays 87 supported varieties synchronized from metadata.json', async ({ page }) => {
    await page.goto('/varieties', { waitUntil: 'networkidle' });
    await expect(page.getByText(/87 supported/i)).toBeVisible({ timeout: 15_000 });
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth - window.innerWidth,
    );
    expect(overflow).toBeLessThanOrEqual(0);
  });

  test('classifies Basmati on /inspect, renders Top5ConfidenceChart + aria-live, and passes WCAG 2.1 AA', async ({
    page,
  }) => {
    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];
    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    });
    page.on('pageerror', (err) => pageErrors.push(err.message));

    await page.goto('/inspect', { waitUntil: 'networkidle' });
    await page.locator('input[type="file"]').first().setInputFiles(BASMATI_SAMPLE);

    await expect(page.getByText('PREDICTED VARIETY')).toBeVisible({ timeout: 25_000 });
    await expect(page.getByRole('heading', { name: 'Basmati' })).toBeVisible();

    // Verify Top5ConfidenceChart progressbar accessibility attributes
    const progressBars = page.getByRole('progressbar');
    await expect(progressBars).toHaveCount(5);
    const firstBar = progressBars.first();
    await expect(firstBar).toHaveAttribute('aria-valuemin', '0');
    await expect(firstBar).toHaveAttribute('aria-valuemax', '100');
    const nowAttr = await firstBar.getAttribute('aria-valuenow');
    expect(Number(nowAttr)).toBeGreaterThan(0);

    // Verify sr-only aria-live="polite" region
    const liveRegion = page.locator('[aria-live="polite"][aria-atomic="true"].sr-only');
    await expect(liveRegion).toBeAttached();
    await expect(liveRegion).toContainText(/Basmati/i);

    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth - window.innerWidth,
    );
    expect(overflow).toBeLessThanOrEqual(0);

    // Automated WCAG 2.1 AA scan on /inspect
    const axe = await new AxeBuilder({ page })
      .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
      .analyze();
    expect(axe.violations, formatAxeViolations(axe.violations)).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  test('passes WCAG 2.1 AA scan and zero errors on /camera', async ({ page }) => {
    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];
    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    });
    page.on('pageerror', (err) => pageErrors.push(err.message));

    await page.goto('/camera', { waitUntil: 'networkidle' });
    await page.waitForFunction(
      () => /no rice detected|unsuitable|unknown|identified|uncertain|%/i.test(document.body.innerText),
      { timeout: 20_000 },
    ).catch(() => {});
    await page.waitForTimeout(800);

    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth - window.innerWidth,
    );
    expect(overflow).toBeLessThanOrEqual(0);

    const axe = await new AxeBuilder({ page })
      .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa'])
      .analyze();
    expect(axe.violations, formatAxeViolations(axe.violations)).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(pageErrors).toEqual([]);
  });

  test('supports offline PWA inference after initial model load', async ({ page, context }) => {
    await page.goto('/inspect', { waitUntil: 'networkidle' });
    await page.evaluate(async () => {
      if ('serviceWorker' in navigator) {
        await navigator.serviceWorker.ready;
        if (!navigator.serviceWorker.controller) {
          await new Promise<void>((resolve) => {
            navigator.serviceWorker.addEventListener('controllerchange', () => resolve(), {
              once: true,
            });
            setTimeout(resolve, 3000);
          });
        }
      }
    });

    // Trigger initial inference so /models/* assets are cached by Workbox
    await page.locator('input[type="file"]').first().setInputFiles(BASMATI_SAMPLE);
    await expect(page.getByText('PREDICTED VARIETY')).toBeVisible({ timeout: 25_000 });

    // Switch offline, reload, and re-run Basmati classification
    await context.setOffline(true);
    await page.reload({ waitUntil: 'domcontentloaded' });
    await page.locator('input[type="file"]').first().setInputFiles(BASMATI_SAMPLE);
    await expect(page.getByText('PREDICTED VARIETY')).toBeVisible({ timeout: 25_000 });
    await expect(page.getByRole('heading', { name: 'Basmati' })).toBeVisible();
    await context.setOffline(false);
  });
});
