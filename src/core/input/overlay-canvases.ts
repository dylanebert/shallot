import type { Resource } from "../../engine";

/** Overlay roots and their owning canvases for one World. Host adapters use this ownership to
 * route UI engagement to the same canvas; it does not forward pointer input to the canvas. */
export const OverlayCanvases: Resource<Map<HTMLElement, HTMLElement>> = {
    create: () => new Map(),
};
