import type { Capture } from "./capture";

export function firstCanvas(): HTMLCanvasElement | undefined {
    if (typeof document === "undefined") return undefined;
    const canvas = document.querySelector("canvas");
    return canvas instanceof HTMLCanvasElement ? canvas : undefined;
}

export function canvasIndex(canvas: HTMLCanvasElement): number {
    return typeof document === "undefined"
        ? 0
        : Math.max(0, Array.from(document.querySelectorAll("canvas")).indexOf(canvas));
}

export function deviceScale(): number {
    return (typeof window === "undefined" ? 1 : window.devicePixelRatio) || 1;
}

export function imageDecoder(): typeof decodeImage | undefined {
    return typeof createImageBitmap === "undefined" ? undefined : decodeImage;
}

function decodeImage(blob: Blob): Promise<ImageBitmap> {
    // glTF bytes define the color values; straight alpha preserves cutout and blend edges.
    return createImageBitmap(blob, { premultiplyAlpha: "none", colorSpaceConversion: "none" });
}

export async function captureUnboundCanvas(canvas: HTMLCanvasElement): Promise<Capture> {
    const url = await new Promise<string>((done) =>
        requestAnimationFrame(() => done(canvas.toDataURL("image/png"))),
    );
    const bitmap = await createImageBitmap(await (await fetch(url)).blob());
    try {
        const surface = new OffscreenCanvas(bitmap.width, bitmap.height);
        const context = surface.getContext("2d");
        if (!context) throw new Error("capture refused: no 2d context for the capture surface");
        context.drawImage(bitmap, 0, 0);
        const image = context.getImageData(0, 0, surface.width, surface.height);
        return {
            rgba: image.data,
            width: image.width,
            height: image.height,
            identity: {
                width: image.width,
                height: image.height,
                surface: "final-canvas",
                encoding: "rgba8-tight",
            },
        };
    } finally {
        bitmap.close();
    }
}
