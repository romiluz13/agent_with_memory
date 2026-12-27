// What a visitor does, in a real browser.
import AxeBuilder from '@axe-core/playwright';
import { expect, test } from '@playwright/test';

const SIZES = { 'small phone': [360, 640], phone: [390, 844], tablet: [768, 1024], desktop: [1440, 900] };

const SENTENCE = 'I live in Oslo.';

const size = (part) => part.evaluate((e) => parseFloat(getComputedStyle(e).fontSize));

/* The sentences of the copies that nothing covers, so that a person can read them. */
const readable = (page) => page.evaluate(() => [...document.querySelectorAll('.removed .found')].filter((found) => {
  const box = found.getBoundingClientRect();
  return document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2) === found;
}).length);

for (const [name, [width, height]] of Object.entries(SIZES)) {
  test(`${name}: delete, turn, forget, turn`, async ({ page }) => {
    const problems = [];
    const elsewhere = [];
    page.on('pageerror', (error) => problems.push(error.message));
    page.on('console', (message) => message.type() === 'error' && problems.push(message.text()));
    page.on('request', (request) => request.url().startsWith('http://127.0.0.1') || request.url().startsWith('data:') || elsewhere.push(request.url()));
    await page.setViewportSize({ width, height });
    await page.goto('');

    await expect(page.locator('h1')).toContainText('You deleted it.', { useInnerText: true });
    await expect(page.locator('.count .if-deleted strong')).toBeInViewport({ ratio: 1 });
    const four = await size(page.locator('.count .if-deleted strong'));
    for (const found of await page.locator('.removed .found').all()) {
      // The sentence is the loudest thing on a card.
      expect(await found.evaluate((e) => e.offsetWidth / e.parentElement.offsetWidth)).toBeGreaterThanOrEqual(0.55);
      expect(await size(found)).toBeGreaterThanOrEqual(14);
      expect(await size(found)).toBeGreaterThan(await size(found.locator('..').locator('.kind')));
    }
    await expect(page.getByRole('figure')).toContainText(SENTENCE);
    await page.getByRole('slider', { name: 'Turn the stack' }).fill('30');
    await page.getByLabel('Forget with this library').check({ force: true });

    await expect(page.locator('h1')).toContainText('Forget it instead.', { useInnerText: true });
    await expect(page.locator('.count .if-deleted')).toBeHidden();
    const zero = page.locator('.count .zero');
    await expect(zero).toContainText('0 of the documents this application reads', { useInnerText: true });
    expect(await size(zero.locator('strong'))).toBe(four);
    const reach = page.locator('.count .reach');
    expect(await size(reach)).toBe(await size(zero));
    expect((await reach.boundingBox()).y - (await zero.boundingBox()).y - (await zero.boundingBox()).height).toBeLessThan(16);
    // No name is left for the dashed lines to cross.
    for (const name of await page.locator('.ours .sheet:not(.front) .kind').all()) await expect(name).toBeHidden({ timeout: 3000 });
    await expect(page.locator('.ours .front .kind')).not.toContainText('message');
    // Gone for the eye and for a screen reader.
    for (const found of await page.locator('.ours .found').all()) await expect(found).toBeHidden({ timeout: 3000 });
    expect(await page.getByRole('figure').ariaSnapshot()).not.toContain(SENTENCE);
    // Each empty place has a place of its own, none on the front sheet.
    const places = await page.locator('.ours .sheet').evaluateAll((all) => all.map((e) => Math.round(e.getBoundingClientRect().y)));
    expect(new Set(places).size).toBe(places.length);
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    expect(problems).toEqual([]);
    expect(elsewhere).toEqual([]);
  });
}

for (const [name, [width, height]] of Object.entries(SIZES)) {
  test(`${name}: every copy can be read within a second`, async ({ page }) => {
    await page.setViewportSize({ width, height });
    const began = Date.now();
    await page.goto('');

    await expect.poll(() => readable(page), { timeout: 1000 }).toBe(4);
    expect(Date.now() - began).toBeLessThan(1000);
  });
}

test.describe('with forced colours', () => {
  test.use({ contextOptions: { forcedColors: 'active' } });

  test('the chosen way shows, and no forgotten sentence does', async ({ page }) => {
    await page.goto('');
    // What is painted, because the browser swaps the colours after it has computed the style.
    const painted = async (name) => {
      const png = (await page.getByRole('radio', { name }).locator('+ span').screenshot()).toString('base64');
      return page.evaluate(async (data) => {
        const image = await createImageBitmap(new Blob([Uint8Array.from(atob(data), (c) => c.charCodeAt(0))]));
        const canvas = new OffscreenCanvas(image.width, image.height).getContext('2d');
        canvas.drawImage(image, 0, 0);
        return canvas.getImageData(image.width - 4, 4, 1, 1).data.join();
      }, png);
    };
    expect(await painted('Delete with RemoveMessage')).not.toBe(await painted('Forget with this library'));

    await page.getByLabel('Forget with this library').check({ force: true });
    for (const found of await page.locator('.ours .found').all()) await expect(found).toBeHidden({ timeout: 3000 });
  });
});

for (const [name, [width, height]] of Object.entries({ 'a phone on its side': [844, 390], 'at 200% zoom': [720, 450] })) {
  test(`${name}: each sentence stays on its card, and the slab off the slider`, async ({ page }) => {
    await page.setViewportSize({ width, height });
    await page.goto('');
    await page.evaluate(() => Promise.all(document.getAnimations().map((a) => a.finished)));

    for (const found of await page.locator('.removed .found').all()) {
      expect(await found.evaluate((e) => e.scrollWidth - e.clientWidth)).toBeLessThanOrEqual(0);
      expect(await found.evaluate((e) => e.offsetLeft + e.offsetWidth - e.parentElement.clientWidth)).toBeLessThanOrEqual(0);
    }
    const slab = await page.locator('.removed .tray').boundingBox();
    expect((await page.getByRole('slider').boundingBox()).y).toBeGreaterThanOrEqual(slab.y + slab.height);
  });
}

test('the first screen of a phone says what it is for, and leads to "Use it"', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('');

  for (const name of ['LangChain', 'LangGraph', 'MongoDB']) await expect(page.locator('header .what')).toContainText(name);
  await expect(page.locator('header .what')).toBeInViewport({ ratio: 1 });
  await expect(page.locator('.count .if-deleted')).toContainText('LangGraph saves a copy of the conversation at each step');
  const slider = await page.getByRole('slider').boundingBox();
  const buttons = await page.locator('fieldset').boundingBox();
  expect(buttons.y - slider.y - slider.height).toBeGreaterThanOrEqual(8); // Room for the focus frame.

  const tryIt = page.getByRole('link', { name: 'Try it' });
  await expect(tryIt).toBeInViewport({ ratio: 1 });
  await tryIt.click();
  await expect(page.getByRole('heading', { name: 'Use it' })).toBeInViewport();
  await expect(page.getByText('uv run --no-dev demo')).toBeInViewport();
});

test('keyboard only: turn the stack and switch to forget', async ({ page }) => {
  await page.goto('');
  const slider = page.getByRole('slider', { name: 'Turn the stack' });
  const tab = async (to) => {
    for (let i = 0; i < 20 && !(await to.evaluate((e) => e === document.activeElement)); i++) await page.keyboard.press('Tab');
    await expect(to).toBeFocused();
  };

  await tab(slider);
  await page.keyboard.press('Home');
  await expect(slider).toHaveValue('0');
  await expect.poll(() => readable(page)).toBe(0);
  await page.keyboard.press('End');
  await page.locator('.stage').evaluate((e) => e.scrollIntoView()); // Tab had scrolled to the slider.
  await expect.poll(() => readable(page)).toBe(4);

  await page.goto(''); // Tab goes on from the slider otherwise.
  await tab(page.getByRole('radio', { name: 'Delete with RemoveMessage' }));
  await page.keyboard.press('ArrowRight');
  await expect(page.getByRole('radio', { name: 'Forget with this library' })).toBeChecked();
  await expect(page.locator('.count .zero')).toBeVisible();
  const outline = await page.locator('fieldset input:focus + span').evaluate((e) => getComputedStyle(e).outlineStyle);
  expect(outline).toBe('solid');
});

test.describe('without script', () => {
  test.use({ javaScriptEnabled: false });

  test('the copies stand turned, and the switch still works', async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto('');

    await expect.poll(() => readable(page), { timeout: 3000 }).toBe(4);
    await expect(page.getByRole('slider')).toBeHidden();
    // Asked again and again, because Firefox settles no promise in a page without script.
    const moving = () => document.getAnimations().filter((a) => a.playState === 'running').length;
    await expect.poll(() => page.evaluate(moving)).toBe(0);
    const slab = await page.locator('.removed .tray').boundingBox();
    const choice = await page.getByRole('group').boundingBox();
    expect(choice.y - (slab.y + slab.height)).toBeGreaterThanOrEqual(8);
    await page.getByLabel('Forget with this library').check({ force: true });
    await expect(page.locator('.count .zero')).toBeVisible();
    await expect(page.locator('.count .reach')).toBeVisible();
  });
});

test.describe('with reduced motion', () => {
  test.use({ reducedMotion: 'reduce' });

  test('nothing moves', async ({ page }) => {
    await page.goto('');

    expect(await readable(page)).toBe(4);
    await page.getByLabel('Forget with this library').check({ force: true });
    expect(await page.evaluate(() => document.getAnimations().length)).toBe(0);
  });
});

for (const state of ['Delete with RemoveMessage', 'Forget with this library']) {
  test(`no serious accessibility fault: ${state}`, async ({ page }) => {
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await page.goto('');
    await page.getByLabel(state).check({ force: true });
    const { violations } = await new AxeBuilder({ page }).analyze();

    expect(violations.filter((v) => ['serious', 'critical'].includes(v.impact)).map((v) => [v.id, v.nodes.map((n) => n.target)])).toEqual([]);
  });
}
