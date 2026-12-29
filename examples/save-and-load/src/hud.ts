import type { Plugin, System } from "@dylanebert/shallot";
import { mountOverlay } from "@dylanebert/shallot/dom";
import { count, Game, loadGame, newGame, saveGame, saveLabel } from "./game";

export const HudPlugin: Plugin = {
    name: "hud",
    systems: [
        {
            group: "setup",
            setup(world) {
                if (typeof document === "undefined") return;
                const container = mountOverlay(document.querySelector("canvas"), world);
                const root = document.createElement("section");
                root.className = "save-hud";
                root.onmousedown = (event) => event.preventDefault();
                root.setAttribute("aria-label", "Game controls");
                root.innerHTML = `<h1><output aria-label="Coins">0 coins</output></h1><div class="hud"><button>New game <kbd>N</kbd></button><button><span>Save</span> <kbd>S</kbd></button><button>Load <kbd>L</kbd></button></div>`;
                const buttons = root.querySelectorAll("button");
                for (const button of buttons) {
                    button.tabIndex = -1;
                    button.onfocus = () => button.blur();
                }
                buttons[0]!.onclick = () => newGame(world);
                buttons[1]!.onclick = () => saveGame(world);
                buttons[2]!.onclick = () => loadGame(world);
                const keys = root.querySelectorAll("kbd");
                const coins = root.querySelector("output")!;
                const label = buttons[1]!.querySelector("span")!;
                const read: System = {
                    name: "Hud/Read",
                    group: "draw",
                    update(world) {
                        const game = world.resource(Game);
                        for (const key of keys) key.hidden = game.touch;
                        coins.textContent = `${count(world)} coins`;
                        buttons[2]!.disabled = !game.saved;
                        label.textContent = saveLabel(world);
                    },
                };
                container.append(root);
                world.addSystem(read);
                read.update!(world);
                world.onDispose(() => {
                    world.removeSystem(read);
                    root.remove();
                });
            },
        },
    ],
};
