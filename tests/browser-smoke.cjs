/* Optional end-to-end smoke test against a running LOCAL server with real inference.
 * npm install --prefix artifacts/browser-test playwright
 * NODE_PATH="$PWD/artifacts/browser-test/node_modules" node tests/browser-smoke.cjs
 * AUDIO_FIXTURE may point to a speech WAV; BASE_URL defaults to localhost:8765.
 */
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');

(async () => {
  const baseURL = process.env.BASE_URL || 'http://127.0.0.1:8765';
  assert(['127.0.0.1', 'localhost'].includes(new URL(baseURL).hostname), 'Smoke tests modify history; use a local server only.');
  const audio = path.resolve(process.env.AUDIO_FIXTURE || 'test.wav');
  const browser = await chromium.launch({
    headless: true,
    executablePath: process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    args: ['--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream', `--use-file-for-fake-audio-capture=${audio}`],
  });
  const errors = [];
  const observations = {};
  try {
    const context = await browser.newContext({ permissions: ['microphone'], viewport: { width: 1365, height: 1000 } });
    const page = await context.newPage();
    page.on('pageerror', error => errors.push(String(error)));
    await page.goto(baseURL);
    await page.locator('[data-view="insights"]').click();
    await page.waitForFunction(() => Chart.getChart('timeline-chart')?.data.labels.length === 14);
    assert.equal(await page.evaluate(() => Chart.getChart('timeline-chart').data.datasets[0].data.reduce((a,b) => a+b,0)), 0);
    await page.locator('[data-view="dashboard"]').click();
    await page.locator('#file-input').setInputFiles(audio);
    await page.locator('#btn-analyze').click();
    await page.waitForFunction(() => sessionStorage.getItem('avd-pending-job'));
    await page.reload(); // A reload must resume polling instead of losing the analysis.
    await page.locator('#result-area').waitFor({ state: 'visible', timeout: 120000 });
    observations.upload = await page.locator('#result-area').innerText();
    assert(!observations.upload.includes('Duration\n—'));
    assert(observations.upload.includes('garystafford/wav2vec2-deepfake-voice-detector'));
    await page.waitForFunction(() => document.getElementById('stat-total').textContent === '1');
    const stranger = await browser.newContext();
    const other = await stranger.newPage();
    await other.goto(baseURL);
    assert.equal((await (await other.request.get(baseURL + '/api/stats')).json()).data.total, 0);
    await stranger.close();
    await page.locator('[data-view="history"]').click();
    await page.locator('#history-tbody button').waitFor();
    assert.equal(await page.locator('#history-tbody tr').count(), 1);
    await page.locator('[data-view="insights"]').click();
    await page.waitForFunction(() => Chart.getChart('timeline-chart')?.data.datasets[0].data.reduce((a,b)=>a+b,0) === 1);
    await page.locator('#theme-toggle').click();
    assert.equal(await page.locator('html').getAttribute('data-theme'), 'dark');
    await page.locator('[data-view="dashboard"]').click();
    await page.locator('[data-tab="record"]').click();
    await page.locator('#btn-start-rec').click();
    await page.locator('#r-recording').waitFor({ state: 'visible' });
    await page.waitForTimeout(3500);
    await page.locator('#btn-stop-rec').click();
    await page.locator('#r-ready').waitFor({ state: 'visible' });
    await page.locator('#btn-rec-analyze').click();
    await page.waitForFunction(() => document.getElementById('result-meta').textContent.includes('recording-'), { timeout: 120000 });
    observations.recording = await page.locator('#result-area').innerText();
    assert(!observations.recording.includes('File\n—'));
    await page.waitForFunction(() => document.getElementById('stat-total').textContent === '2');
    await page.locator('#file-input').setInputFiles({ name: 'corrupt.wav', mimeType: 'audio/wav', buffer: Buffer.from('invalid audio') });
    await page.locator('#btn-analyze').click();
    await page.locator('#analysis-error').filter({ hasText: 'Cannot read this audio.' }).waitFor({ state: 'visible', timeout: 30000 });
    await page.locator('#btn-remove').click();
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(350); // Let the responsive sidebar transition finish.
    observations.mobileOverflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth);
    assert.equal(observations.mobileOverflow, false);
    fs.mkdirSync('artifacts', { recursive: true });
    await page.screenshot({ path: 'artifacts/browser-mobile.png', fullPage: true });
    await page.setViewportSize({ width: 1365, height: 1000 });
    await page.locator('[data-view="history"]').click();
    await page.locator('#history-tbody button').first().click();
    await page.waitForFunction(() => document.querySelectorAll('#history-tbody button').length === 1);
    page.once('dialog', dialog => dialog.accept());
    await page.getByRole('button', { name: 'Clear all' }).click();
    await page.getByText('No analyses yet.', { exact: true }).waitFor();
    assert.deepEqual(errors, []);
    observations.pageErrors = errors;
    console.log(JSON.stringify(observations, null, 2));
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
