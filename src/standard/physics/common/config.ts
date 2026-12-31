/** Copies definition data, rounding its numbers at the f32 boundary; userData remains opaque. */
export function froundConfig<T>(value: T): T {
    if (typeof value === "number") return Math.fround(value) as T;
    if (value === null || typeof value !== "object") return value;
    if (Array.isArray(value)) return value.map(froundConfig) as T;
    // Spreading first keeps the source's property layout.
    const out = { ...value } as Record<string, unknown>;
    for (const key in out) if (key !== "userData") out[key] = froundConfig(out[key]);
    return out as T;
}
