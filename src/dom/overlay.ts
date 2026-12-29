import { OverlayCanvases } from "../core/input/overlay-canvases";
import type { World } from "../engine";

/**
 * Mount an overlay filling the canvas's parent, or document.body when there is no parent.
 * The parent must be connected before mounting.
 * Its contents keep CSS pixels, scaled only by device pixel ratio, as browser UI and Bevy's
 * default `UiScale` of 1 do.
 * Layout and paint containment bounds absolute and fixed descendants to the overlay.
 * Pointer events pass through; UI panels must re-enable them.
 * With `world`, registers canvas ownership for host input; disposal removes that registration,
 * removes the overlay and restores the parent's prior inline `position`.
 * Without it, the caller removes the overlay; the parent's `position` is not restored.
 */
export function mountOverlay(canvas: HTMLElement | null, world?: World): HTMLDivElement {
    const parent = canvas?.parentElement ?? document.body;
    const prior = parent.style.position;
    parent.style.position = "relative";
    const overlay = document.createElement("div");
    overlay.style.cssText =
        "position:absolute;inset:0;pointer-events:none;z-index:1;contain:layout paint;overflow:hidden";
    parent.appendChild(overlay);
    const ownership = world?.resource(OverlayCanvases);
    if (canvas) ownership?.set(overlay, canvas);
    world?.onDispose(() => {
        ownership?.delete(overlay);
        overlay.remove();
        parent.style.position = prior;
    });
    return overlay;
}
