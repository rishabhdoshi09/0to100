import { expect, test } from '@playwright/test'

// Product Acceptance's fixture lane runs the whole desk on labelled synthetic
// history (scripts/acceptance_fixture_history.py). The desk must say so where
// the operator looks first, and must never show the label on official data.
test('the desk labels acceptance-fixture history and only fixture history', async ({ page, request }) => {
  const health = await (await request.get('http://127.0.0.1:8765/api/health')).json()
  const provenance = String(health?.history?.provenance || '')
  await page.goto('/')
  const pill = page.getByTestId('fixture-data-pill')
  if (provenance === 'FIXTURE') {
    await expect(pill).toBeVisible({ timeout: 30_000 })
    await expect(pill).toContainText('FIXTURE DATA')
    await expect(pill).toContainText('NOT MARKET PRICES')
  } else {
    await page.waitForTimeout(12_000)          // one health poll
    await expect(pill).toHaveCount(0)
  }
})
