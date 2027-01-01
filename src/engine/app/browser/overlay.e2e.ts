import { expect, test } from "playwright/test";

test.use({ deviceScaleFactor: 1.333 });

test("overlay text keeps its CSS size on a 4K canvas at device scale 1.333", async ({ page }) => {
    await page.setViewportSize({ width: 2880, height: 1620 });
    await page.goto("/overlay.html");
    const text = page.locator("span");
    await expect(text).toHaveCSS("font-size", "14px");
    expect((await text.boundingBox())!.height).toBeCloseTo(20, 1);
    const overlay = (await text.locator("..").boundingBox())!;
    expect(overlay.width).toBeCloseTo(2880, 0);
    expect(overlay.height).toBeCloseTo(1620, 0);
});

test("the overlay lies over the canvas, passes its pointer through except at a panel, and holds what it contains", async ({
    page,
}) => {
    await page.goto("/overlay.html");
    await page.locator("span").waitFor();
    // The parent ends above the page's, so a fixed child held by the overlay moves with it.
    await page
        .locator("div")
        .first()
        .evaluate((parent) => {
            parent.style.margin = "50px";
            parent.style.width = "400px";
            parent.style.height = "300px";
        });
    const at = (x: number, y: number) =>
        page.evaluate(([x, y]) => document.elementFromPoint(x!, y!)?.tagName, [x, y]);
    const text = (await page.locator("span").boundingBox())!;
    expect(await at(text.x + text.width / 2, text.y + text.height / 2)).toBe("SPAN");
    expect(await at(60, 60)).toBe("CANVAS");
    const fixed = (await page.locator("b").boundingBox())!;
    expect([fixed.x, fixed.y]).toEqual([410, 50]);
});
