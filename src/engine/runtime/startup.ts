/** Emit a `shallot:startup` observation when the host supplies a window event target. @internal */
export function reportStartup(detail: { kind: string; [field: string]: unknown }): void {
    const { window } = globalThis as typeof globalThis & { window?: EventTarget };
    window?.dispatchEvent(new CustomEvent("shallot:startup", { detail }));
}
