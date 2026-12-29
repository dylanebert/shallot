import { mock } from "bun:test";
import * as headlessRendering from "#rendering-host";
import * as webRendering from "../src/core/rendering/host.web";

const rendering = { ...headlessRendering };

/** Select the browser rendering host for a test that supplies its own browser globals. */
export function useWebRenderingHost(): () => void {
    const path = import.meta.resolve("#rendering-host");
    mock.module(path, () => webRendering);
    return () => mock.module(path, () => rendering);
}
