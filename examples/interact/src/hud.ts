import type { Plugin, System } from "@dylanebert/shallot";
import { mountOverlay } from "@dylanebert/shallot/dom";
import { Hint } from "./interact";
import { mountTouchButton, TouchControls } from "./player";

export const HudPlugin: Plugin = {
    name: "hud",
    systems: [
        {
            group: "setup",
            setup(world) {
                if (typeof document === "undefined") return;
                const container = mountOverlay(document.querySelector("canvas"), world);
                mountTouchButton(container, world, "Use", "KeyE");
                const root = document.createElement("div");
                root.className = "interact-hud";
                root.innerHTML = `<span class="reticle"><span class="reticle-dot" hidden></span></span><div class="hint" hidden><span class="key-slot"><kbd>E</kbd><svg class="hold-ring" viewBox="0 0 48 48"><circle class="track" cx="24" cy="24" r="22"/><circle class="progress" cx="24" cy="24" r="22" pathLength="1"/></svg></span><span class="action"></span></div>`;
                container.append(root);
                const hint = root.querySelector<HTMLElement>(".hint")!;
                const dot = root.querySelector<HTMLElement>(".reticle-dot")!;
                const ring = root.querySelector<SVGElement>(".hold-ring")!;
                const progress = root.querySelector<SVGElement>(".progress")!;
                const action = root.querySelector<HTMLElement>(".action")!;
                const key = root.querySelector("kbd")!;
                const read: System = {
                    name: "Hud/Read",
                    group: "draw",
                    update(world) {
                        const state = world.resource(Hint);
                        key.textContent = world.resource(TouchControls).used ? "Use" : "E";
                        hint.hidden = !state.target;
                        dot.hidden = !state.target;
                        action.textContent = state.action;
                        ring.style.visibility = state.hold ? "visible" : "hidden";
                        progress.style.strokeDasharray = `${state.progress} 1`;
                    },
                };
                world.addSystem(read);
                world.onDispose(() => {
                    world.removeSystem(read);
                    root.remove();
                });
            },
        },
    ],
};
