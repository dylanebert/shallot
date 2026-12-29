import type { Plugin } from "@dylanebert/shallot";
import { mountOverlay } from "@dylanebert/shallot/dom";
import { flushSync, mount, unmount } from "svelte";
import { Viewer } from "./app";
import Hud from "./Hud.svelte";

export const HudPlugin: Plugin = {
    name: "hud",
    systems: [
        {
            group: "setup",
            setup(world) {
                if (typeof document === "undefined") return;
                const canvas = document.querySelector("canvas");
                const scene = world.resource(Viewer).active;
                if (!canvas || !scene) return;
                const target = mountOverlay(canvas, world);
                const component = flushSync(() =>
                    mount(Hud, { target, props: { canvas, scene, world } }),
                );
                world.onDispose(() => void unmount(component));
            },
        },
    ],
};
