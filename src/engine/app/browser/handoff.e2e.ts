import { expect, test } from "playwright/test";

test("HUD setup mounts after loading handoff and before the first draw", async ({ page }) => {
    await page.goto("/handoff.html");
    await page.waitForFunction(() => Reflect.get(window, "done"));
    expect(await page.evaluate(() => Reflect.get(window, "events"))).toEqual([
        "show",
        "complete",
        "remove screen",
        "mount",
        "draw",
        "plugin dispose",
        "UI cleanup",
    ]);
    await expect(page.locator("canvas + div")).toHaveCount(0);
});

test("a mount failure after runApp reaches the caller, not the loading screen", async ({
    page,
}) => {
    await page.goto("/handoff.html?fail");
    await page.waitForFunction(() => Reflect.get(window, "done"));
    expect(await page.evaluate(() => Reflect.get(window, "events"))).toEqual([
        "show",
        "complete",
        "remove screen",
        "mount",
        "mount rejected",
        "plugin dispose",
        "UI cleanup",
    ]);
    await expect(page.locator("canvas + div")).toHaveCount(0);
});
