import type { Plugin } from "@dylanebert/shallot";
import { mountOverlay } from "@dylanebert/shallot/dom";
import { mount, unmount } from "svelte";
import Hud from "./Hud.svelte";

export const HudPlugin: Plugin = {
    name: "hud",
    systems: [
        {
            group: "setup",
            setup(world) {
                if (typeof document === "undefined") return;
                const target = mountOverlay(document.querySelector("canvas"), world);
                const component = mount(Hud, { target, props: { world } });
                world.onDispose(() => void unmount(component));
            },
        },
    ],
};
