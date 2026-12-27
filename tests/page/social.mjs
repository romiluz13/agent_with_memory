// The picture that a link to the page shows: the turned stack and its recorded number.
import { chromium } from '@playwright/test';
import { fileURLToPath } from 'node:url';

const port = process.env.PORT ?? 8640;
const browser = await chromium.launch({ channel: process.env.CHANNEL });
const context = await browser.newContext({ viewport: { width: 1200, height: 630 }, reducedMotion: 'reduce', bypassCSP: true });
const page = await context.newPage();
await page.goto(`http://127.0.0.1:${port}/agent_with_memory/`);
await page.addStyleTag({ content: `
  header { padding-top: 24px; } header a, .choose, .story, .turn, .condition ~ p { display: none !important; }
  .look { grid-template: 'h1 stage' auto 'count stage' 1fr / minmax(0, 1fr) minmax(0, 1fr); padding-top: 40px; }
  .stage { width: 540px; align-self: start; margin-top: -20px; } h1 { font-size: 60px; }` });
await page.evaluate(() => document.fonts.ready);
await page.screenshot({ path: fileURLToPath(new URL('../../site/social.png', import.meta.url)) });
await browser.close();
