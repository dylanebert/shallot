declare global {
    interface CSSStyleDeclaration {
        imageRendering: string;
    }

    interface DOMRect {
        width: number;
        height: number;
    }

    interface HTMLCanvasElement {
        width: number;
        height: number;
        readonly clientWidth: number;
        readonly clientHeight: number;
        id: string;
        readonly style: CSSStyleDeclaration;
        getBoundingClientRect(): DOMRect;
    }
}

export function firstCanvas(): HTMLCanvasElement | undefined {
    return undefined;
}

export function canvasIndex(_canvas: HTMLCanvasElement): number {
    return 0;
}

export function deviceScale(): number {
    return 1;
}

export function imageDecoder():
    | ((
          blob: Blob,
      ) => Promise<GPUCopyExternalImageSource & { width: number; height: number; close(): void }>)
    | undefined {
    return undefined;
}

export async function captureUnboundCanvas(_canvas: HTMLCanvasElement): Promise<never> {
    throw new Error("captureFrame refused: no browser page for an unbound canvas");
}
