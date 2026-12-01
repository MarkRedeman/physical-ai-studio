import { SchemaExecutionConfig } from '../../../api/openapi-spec';

export interface Range {
    min: number;
    max: number;
    step: number;
}

/** The action rate slider's range, in Hz. */
export const HZ_RANGE: Range = { min: 5, max: 100, step: 5 };
/** The chunk request threshold slider's range, as the fraction of the chunk left. */
export const THRESHOLD_RANGE: Range = { min: 0, max: 1, step: 0.05 };

/** What the next run uses the model with, as the operator last set it. */
export interface Settings {
    task: string;
    /** Whether the operator set the task: a task a fixed-task model picks by itself does not replace it. */
    taskEdited: boolean;
    /** The model last loaded. */
    modelId: string | null;
    /** Whether the model last loaded still owes its default task: it fills the task once known, if empty. */
    fillPending: boolean;
    mode: SchemaExecutionConfig['mode'];
    threshold: number;
    hz: number;
}

type Field = keyof Settings;

export const DEFAULTS: Settings = {
    task: '',
    taskEdited: false,
    modelId: null,
    fillPending: false,
    mode: 'sync',
    threshold: 0.5,
    // Use the model's training fps once exports record it.
    hz: 30,
};
const FIELDS = Object.keys(DEFAULTS) as Field[];

const fits = (value: unknown, { min, max, step }: Range): value is number => {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < min || value > max) {
        return false;
    }
    const steps = (value - min) / step;
    return Math.abs(steps - Math.round(steps)) < 1e-6;
};

/** Whether a stored value is one the field can take; anything else reads as the default. */
const VALID: { [F in Field]: (value: unknown) => value is Settings[F] } = {
    task: (value): value is string => typeof value === 'string',
    taskEdited: (value): value is boolean => typeof value === 'boolean',
    modelId: (value): value is string => typeof value === 'string',
    fillPending: (value): value is boolean => typeof value === 'boolean',
    mode: (value): value is Settings['mode'] => value === 'sync' || value === 'async',
    threshold: (value): value is number => fits(value, THRESHOLD_RANGE),
    hz: (value): value is number => fits(value, HZ_RANGE),
};

export interface StoredSettings {
    settings: Settings;
    /** Whether reading or writing the settings failed, which a reload cannot recover from. */
    failed: boolean;
}

/**
 * The settings of one project in this tab's session storage, which a reload keeps. A value that
 * cannot be replaced is removed, so a later workspace does not start from it either.
 */
export const projectStorage = (projectId: string) => {
    const key = (field: Field) => `physicalai:inferenceSettings:${projectId}:${field}`;

    /** The stored settings, each missing or invalid one at its default, and whether storage failed. */
    const readAll = (): StoredSettings => {
        const settings = { ...DEFAULTS };
        for (const field of FIELDS) {
            let raw: string | null;
            try {
                raw = window.sessionStorage.getItem(key(field));
            } catch {
                return { settings: DEFAULTS, failed: true };
            }
            try {
                const value: unknown = raw === null ? undefined : JSON.parse(raw);
                if (VALID[field](value)) {
                    Object.assign(settings, { [field]: value });
                }
            } catch {
                // Not JSON: the default stays.
            }
        }
        return { settings, failed: false };
    };

    /** Store ``change``; false if a value could not be stored. */
    const write = (change: Partial<Settings>): boolean => {
        let stored = true;
        for (const [field, value] of Object.entries(change)) {
            try {
                window.sessionStorage.setItem(key(field as Field), JSON.stringify(value));
            } catch {
                stored = false;
                try {
                    window.sessionStorage.removeItem(key(field as Field));
                } catch {
                    // Blocked altogether: nothing stored to go stale.
                }
            }
        }
        return stored;
    };

    return { readAll, write };
};
