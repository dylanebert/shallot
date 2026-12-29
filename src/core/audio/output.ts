import type { Resource } from "../../engine";

/** Audio insertion point. The running audio implementation supplies its context and bus. */
export interface AudioOutputValue {
    context: AudioContext | null;
    /** Connect processor outputs here; the running processor receives the mix at its input. */
    bus: AudioNode | null;
}

export const AudioOutput: Resource<AudioOutputValue> = {
    create: () => ({ context: null, bus: null }),
};
