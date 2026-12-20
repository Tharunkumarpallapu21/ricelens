import { expect, test } from '@playwright/test';

const VIEWPORTS = [
  { width: 360, height: 780, name: 'mobile-360' },
  { width: 390, height: 844, name: 'mobile-390' },
  { width: 768, height: 1024, name: 'tablet-768' },
  { width: 1024, height: 768, name: 'laptop-1024' },
  { width: 1440, height: 900, name: 'desktop-1440' },
  { width: 1920, height: 1080, name: 'wide-1920' },
];

test.describe('GrainVision Studio E2E Verification', () => {
  test('navigates all six primary pages without console errors', async ({ page }) => {
    const consoleErrors: string[] = [];
    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    });
    page.on('pageerror', (err) => consoleErrors.push(err.message));

    await page.goto('/');
    await expect(page.getByRole('heading', { name: 'Every grain has an identity.' })).toBeVisible();
    await expect(page.getByRole('link', { name: /Identify a specimen/i })).toBeVisible();

    await page.getByRole('navigation', { name: 'Primary navigation' }).getByRole('link', { name: 'Identify' }).click();
    await expect(page.getByRole('heading', { name: 'Identify a specimen' })).toBeVisible();

    await page.getByRole('navigation', { name: 'Primary navigation' }).getByRole('link', { name: 'Batch' }).click();
    await expect(page.getByRole('heading', { name: 'Batch Specimen Analysis' })).toBeVisible();

    await page.getByRole('navigation', { name: 'Primary navigation' }).getByRole('link', { name: 'Rice Atlas' }).click();
    await expect(page.getByRole('heading', { name: 'Rice Atlas' })).toBeVisible();
    await page.getByRole('button', { name: /Compare two varieties/i }).click();
    await expect(page.getByText('Side-by-side specimen inspection')).toBeVisible();

    await page.getByRole('navigation', { name: 'Primary navigation' }).getByRole('link', { name: 'Research' }).click();
    await expect(page.getByRole('heading', { name: /Research & Evaluation/i })).toBeVisible();
    await expect(page.getByText('Confusion Matrix')).toBeVisible();

    await page.getByRole('navigation', { name: 'Primary navigation' }).getByRole('link', { name: 'History' }).click();
    await expect(page.getByRole('heading', { name: 'Classification History' })).toBeVisible();

    expect(consoleErrors, `Console errors encountered: ${consoleErrors.join(' | ')}`).toEqual([]);
  });

  test('executes real CNN inference, Grad-CAM, and persists to IndexedDB History', async ({ page }) => {
    await page.goto('/identify');
    // Click held-out Basmati test specimen
    await page.getByRole('button', { name: /Load held-out Basmati test specimen/i }).click();
    await expect(page.getByRole('button', { name: 'Save classification' })).toBeVisible({
      timeout: 30000,
    });
    await expect(page.getByText('Class score distribution')).toBeVisible();

    // Check Grad-CAM view button becomes enabled and works
    const gradCamBtn = page.getByRole('button', { name: 'Grad-CAM', exact: true });
    await expect(gradCamBtn).toBeEnabled();
    await gradCamBtn.click();
    await expect(page.getByLabel('Overlay opacity')).toBeVisible();

    // Save to History and verify persistence after reload
    await page.getByRole('button', { name: 'Save classification' }).click();
    await expect(page.getByRole('button', { name: 'Saved to archive' })).toBeVisible();

    await page.goto('/history');
    await page.reload();
    await expect(page.getByText('basmati-test-1.jpg')).toBeVisible();
  });

  test('toggles light and dark theme with persistence', async ({ page }) => {
    await page.goto('/');
    const html = page.locator('html');
    const before = await html.getAttribute('data-theme');
    await page.getByRole('button', { name: /Switch to (dark|light) appearance/i }).click();
    const after = await html.getAttribute('data-theme');
    expect(after).not.toBe(before);
    await page.reload();
    await expect(html).toHaveAttribute('data-theme', after ?? 'light');
  });

  test('has no horizontal overflow across responsive viewports', async ({ page }) => {
    for (const vp of VIEWPORTS) {
      await page.setViewportSize({ width: vp.width, height: vp.height });
      await page.goto('/');
      const overflow = await page.evaluate(
        () => document.documentElement.scrollWidth - window.innerWidth,
      );
      expect(overflow, `Horizontal overflow at ${vp.name}`).toBeLessThanOrEqual(2);
    }
  });
});
