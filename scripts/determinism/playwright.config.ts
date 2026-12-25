import { fileURLToPath } from "node:url";
import { BROWSER_CONFIG, WEB_SERVER_CONFIG } from "@dylanebert/shallot/testing";
import type { PlaywrightTestConfig } from "playwright/test";

export default {
    ...BROWSER_CONFIG,
    testDir: ".",
    use: { ...BROWSER_CONFIG.use, baseURL: "http://127.0.0.1:4211" },
    projects: [
        { name: "chromium", use: { browserName: "chromium" } },
        // Hosted Windows holds JavaScriptCore on x64, and the Mac run before a release on arm64. On Ubuntu it would add only its apt
        // packages, which the mirror has taken 19 minutes to serve (run 51439493399).
        ...(process.env.GITHUB_ACTIONS === "true" && process.platform === "linux"
            ? []
            : [
                  {
                      name: "webkit",
                      use: { browserName: "webkit" as const, channel: "", launchOptions: {} },
                  },
              ]),
    ],
    webServer: {
        ...WEB_SERVER_CONFIG,
        command: "bunx vite --host 127.0.0.1 --port 4211 --strictPort",
        cwd: fileURLToPath(new URL(".", import.meta.url)),
        url: "http://127.0.0.1:4211",
    },
} satisfies PlaywrightTestConfig;
