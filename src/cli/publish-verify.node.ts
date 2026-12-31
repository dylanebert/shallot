import { afterAll, beforeAll, expect, setDefaultTimeout, test } from "bun:test";
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { publishTestChromium } from "../../scripts/publish-browser";
import { removeTestDirectory } from "../../scripts/test-directory";
import { CROSS_ORIGIN_ISOLATION } from "../project";
import { verifyPublishedGame } from "./publish-verify";

setDefaultTimeout(TIMEOUT.node);
const root = mkdtempSync(join(tmpdir(), "shallot-publish-controls-"));
const directory = join(root, "web");
mkdirSync(directory);
const script = 'dispatchEvent(new CustomEvent("shallot:startup",{detail:{kind:"app"}}));';
let control = "positive";
const SUBPATH = "/html/19938966-2182067/";
let browser: Awaited<ReturnType<typeof publishTestChromium>>;
const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    fetch(request) {
        // A build is also served from the subpath, as an HTML host's upload directory.
        const path = new URL(request.url).pathname.replace(SUBPATH, "/");
        const isolation = control === "absent isolation" ? {} : CROSS_ORIGIN_ISOLATION;
        const file = { "/": "index.html", "/index.html": "index.html", "/game.js": "game.js" }[
            path
        ];
        if (!file) return new Response("missing", { status: 404 });
        return new Response(readFileSync(join(directory, file)), {
            headers: {
                // Files keep the headers a build promises; only the document loses them.
                ...(path === "/" ? isolation : CROSS_ORIGIN_ISOLATION),
                "Content-Type": file === "game.js" ? "application/javascript" : "text/html",
            },
        });
    },
});
beforeAll(async () => {
    browser = await publishTestChromium();
});
afterAll(async () => {
    await browser?.close();
    await server.stop(true);
    await removeTestDirectory(root);
});

for (const [fault, failure] of [
    ["positive", undefined],
    ["absent isolation", "The published page is not cross-origin isolated"],
    [
        "no startup observation",
        `The published page sent no shallot:startup app event within ${TIMEOUT.cheap} ms. Publish verification needs the page to start runApp without interaction.`,
    ],
    [
        "single physics artifact before app startup",
        "Physics initialized the single artifact, not shared.",
    ],
] as const) {
    test(`the publish verifier ${failure ? `rejects ${fault}` : "accepts the isolated, observed positive control"}`, async () => {
        control = fault;
        const startup =
            fault === "no startup observation"
                ? ""
                : fault === "single physics artifact before app startup"
                  ? 'dispatchEvent(new CustomEvent("shallot:startup",{detail:{kind:"physics",threads:1,artifact:"single"}}));'
                  : script;
        writeFileSync(
            join(directory, "index.html"),
            `<link rel="icon" href="data:,"><script>${startup}</script>`,
        );
        writeFileSync(join(directory, "game.js"), "const game = 1;\n");
        const assets = ["index.html", "game.js"].map((path) => ({
            path,
            size: readFileSync(join(directory, path)).length,
        }));
        // The fixture dispatches startup synchronously; its missing signal must fail within the Node tier.
        const result = verifyPublishedGame(
            browser,
            new URL(SUBPATH, server.url).href,
            directory,
            assets,
            TIMEOUT.cheap,
            undefined,
            600,
        );
        if (failure)
            expect(
                await result.then(
                    () => undefined,
                    (error: Error) => error.message,
                ),
            ).toContain(failure);
        else expect(await result).toMatchObject({ hardware: false, adapter: "No GPU required" });
    });
}

test("page resource console failures name the resource URL", async () => {
    control = "positive";
    writeFileSync(
        join(directory, "index.html"),
        '<link rel="icon" href="data:,"><script src="/missing-startup.js"></script>',
    );
    expect(
        await verifyPublishedGame(browser, server.url.href, directory, [], TIMEOUT.cheap).then(
            () => undefined,
            (error: Error) => error.message,
        ),
    ).toContain(`${server.url.href}missing-startup.js`);
});
