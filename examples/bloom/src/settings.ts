export const settings = [
    { field: "intensity", label: "Intensity", min: 0, max: 1, value: 0.15 },
    { field: "lowFrequencyBoost", label: "Low-frequency boost", min: 0, max: 1, value: 0.7 },
    { field: "lowFrequencyBoostCurvature", label: "Boost curvature", min: 0, max: 1, value: 0.95 },
    { field: "highPassFrequency", label: "High-pass frequency", min: 0.01, max: 1, value: 1 },
    { field: "threshold", label: "Threshold", min: 0, max: 100, value: 0 },
    { field: "thresholdSoftness", label: "Threshold softness", min: 0, max: 1, value: 0 },
    { field: "scale", label: "Horizontal scale", min: 0, max: 8, value: 1 },
] as const;
