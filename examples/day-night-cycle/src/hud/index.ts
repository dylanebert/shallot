import type { Plugin } from "@dylanebert/shallot";
import { mountOverlay } from "@dylanebert/shallot/dom";
import { mount, unmount } from "svelte";
import Hud from "./Clock.svelte";

export const HudPlugin: Plugin = {
    name: "hud",
    systems: [
        {
            group: "setup",
            setup(world) {
                if (typeof document === "undefined") return;
                const container = mountOverlay(document.querySelector("canvas"), world);
                const component = mount(Hud, { target: container, props: { world } });
                world.onDispose(() => void unmount(component));
            },
        },
    ],
};
