import { DiagnosticsStore, type Plugin, type System } from "@dylanebert/shallot";
import { mountOverlay } from "@dylanebert/shallot/dom";
import { mountTouchButton, TouchControls } from "./player";
import { network } from "./runtime";

export const HudPlugin: Plugin = {
    name: "hud",
    systems: [
        {
            group: "setup",
            setup(world) {
                if (typeof document === "undefined") return;
                const container = mountOverlay(document.querySelector("canvas"), world);
                const touch = world.resource(TouchControls);
                touch.grab = mountTouchButton(container, world, "Grab", "grab");
                touch.throw = mountTouchButton(container, world, "Throw", "throw");
                const reticle = document.createElement("span");
                reticle.className = "reticle";
                reticle.ariaHidden = "true";
                const dot = document.createElement("span");
                dot.className = "reticle-dot";
                reticle.append(dot);
                container.append(reticle);
                const topology = network(world);
                const panel = document.createElement("details");
                panel.className = "ec controls hud";
                panel.ariaLabel = "Network simulator";
                const summary = document.createElement("summary");
                summary.className = "panel-title";
                const output = document.createElement("output");
                output.title = "Measured round trip";
                output.dataset.measuredRtt = "";
                summary.append(topology.faults ? "Simulated network " : "Network ", output);
                const fields = document.createElement("div");
                fields.className = "fields";
                const mode = document.createElement("span");
                mode.textContent = topology.faults
                    ? "In-tab server · thin client"
                    : "WebSocket server";
                fields.append(mode);
                for (const [id, label, max, step, value, unit, change] of [
                    [
                        "latency",
                        "Round trip",
                        300,
                        10,
                        2 * (topology.faults?.minDelay ?? 0),
                        "ms",
                        (value: number) => {
                            topology.faults!.minDelay = value / 2;
                            topology.faults!.maxDelay = value / 2;
                        },
                    ],
                    [
                        "loss",
                        "Packet loss",
                        10,
                        1,
                        100 * (topology.faults?.loss ?? 0),
                        "%",
                        (value: number) => {
                            topology.faults!.loss = value / 100;
                        },
                    ],
                ] as const) {
                    const row = document.createElement("div");
                    row.className = "row";
                    const caption = document.createElement("label");
                    caption.htmlFor = id;
                    caption.textContent = label;
                    const slider = document.createElement("div");
                    slider.className = "slider";
                    const input = document.createElement("input");
                    input.id = id;
                    input.type = "range";
                    input.min = "0";
                    input.max = String(max);
                    input.step = String(step);
                    input.value = String(value);
                    input.disabled = !topology.faults;
                    input.tabIndex = -1;
                    input.onfocus = () => input.blur();
                    const output = document.createElement("output");
                    output.htmlFor.add(id);
                    output.value = topology.faults ? `${value}${unit}` : "—";
                    input.oninput = () => {
                        output.value = `${input.value}${unit}`;
                        change(Number(input.value));
                    };
                    slider.append(input, output);
                    row.append(caption, slider);
                    fields.append(row);
                }
                panel.append(summary, fields);
                container.append(panel);
                const update = () => {
                    const store = world.resource(DiagnosticsStore);
                    const roundTrip = store.get("network/round_trip")?.smoothed();
                    const stale = (store.get("network/time_since_receive")?.value() ?? 0) > 1000;
                    output.textContent =
                        roundTrip === undefined
                            ? "no data"
                            : `${roundTrip.toFixed(0)}ms${stale ? " · stale" : ""}`;
                };
                const system: System = { name: "NetworkHud", group: "draw", last: true, update };
                world.addSystem(system);
                update();
                world.onDispose(() => {
                    world.removeSystem(system);
                    panel.remove();
                    reticle.remove();
                });
            },
        },
    ],
};
