import { fileURLToPath } from "node:url";
import { shallot } from "@dylanebert/shallot/vite";

const path = (file: string) => fileURLToPath(new URL(file, import.meta.url));

/** The first-person example's page without the F3 profiler, which samples and reads back while hidden. */
export default {
    root: path("../../../examples/first-person"),
    resolve: { alias: [{ find: /^\.\/src\/app$/, replacement: path("./app.ts") }] },
    plugins: [shallot()],
};
