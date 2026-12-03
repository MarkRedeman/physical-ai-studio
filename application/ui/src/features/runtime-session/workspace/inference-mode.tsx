import { createContext, ReactNode, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';

import {
    Button,
    Disclosure,
    DisclosurePanel,
    DisclosureTitle,
    Flex,
    Item,
    Picker,
    Radio,
    RadioGroup,
    Slider,
    Text,
    TextArea,
    toast,
} from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { SchemaExecutionConfig, SchemaModelControlConfig, SchemaSessionModel } from '../../../api/openapi-spec';
import { INFERENCE_BACKENDS } from '../../models/inference-backends';
import { useProjectId } from '../../projects/use-project';
import { failureOf, useRuntimeSession } from '../runtime-session-provider';
import { HZ_RANGE, projectStorage, Settings, StoredSettings, THRESHOLD_RANGE } from './inference-settings';
import { usePartControls } from './part-controls';
import { PartRow } from './parts-panel';
import { useSessionMode } from './session-mode';

import settingsClasses from './inference-mode.module.css';
import classes from './record-mode.module.css';

const EXECUTION_MODES: { key: SchemaExecutionConfig['mode']; label: string }[] = [
    { key: 'sync', label: 'Synchronous' },
    { key: 'async', label: 'Asynchronous' },
];

/**
 * The default task of the dataset ``model_id`` was trained on: empty if none, undefined while
 * it is not known, which includes a failed fetch: a reload or the next load tries again.
 */
const useDefaultTask = (model_id: string | undefined): string | undefined => {
    const { data: model } = $api.useQuery(
        'get',
        '/api/models/{model_id}',
        {
            params: { path: { model_id: model_id ?? '' } },
        },
        { enabled: model_id !== undefined }
    );
    const dataset_id = model?.model.dataset_id ?? undefined;
    const { data: dataset } = $api.useQuery(
        'get',
        '/api/dataset/{dataset_id}',
        {
            params: { path: { dataset_id: dataset_id ?? '' } },
        },
        { enabled: dataset_id !== undefined }
    );
    if (model === undefined) {
        return undefined;
    }
    if (dataset_id === undefined) {
        return '';
    }
    return dataset === undefined ? undefined : (dataset.default_task ?? '');
};

const STORAGE_FAILED_MESSAGE =
    'This browser does not let Studio store the inference settings: they will not be kept after a reload.';

/** The settings of this project, kept in the tab so a reload starts from what the operator last set. */
const useInferenceSettings = () => {
    const { project_id } = useProjectId();
    // The provider remounts with the session when another project opens in place.
    const storage = useMemo(() => projectStorage(project_id), [project_id]);
    const [opened, setOpened] = useState<StoredSettings>(() => storage.readAll());

    const update = useCallback(
        (change: Partial<Settings>) => {
            const stored = storage.write(change);
            setOpened((open) => ({
                ...open,
                settings: { ...open.settings, ...change },
                failed: open.failed || !stored,
            }));
        },
        [storage]
    );

    // Once per workspace, and only for one that is shown.
    const warned = useRef(false);
    useEffect(() => {
        if (opened.failed && !warned.current) {
            warned.current = true;
            toast.info(STORAGE_FAILED_MESSAGE);
        }
    }, [opened.failed]);

    return { settings: opened.settings, update };
};

const useInferenceState = () => {
    const { state, statuses, isLoading } = useRuntimeSession();
    const { pendingPart } = usePartControls();
    const { mode: selectedMode, run, isPending } = useSessionMode();
    const model_id = state?.model?.model_id;
    const defaultTask = useDefaultTask(model_id);
    const { settings, update } = useInferenceSettings();
    const { task, mode: executionMode, threshold, hz } = settings;

    // Each model loaded owes its default task, which fills the task once known if the task is empty.
    // A failed fetch leaves it owed, for a reload or the next load of that model.
    useEffect(() => {
        if (model_id === undefined) {
            return;
        }
        if (model_id !== settings.modelId) {
            update({ modelId: model_id, fillPending: true });
        } else if (settings.fillPending && defaultTask !== undefined) {
            update(task === '' ? { task: defaultTask, taskEdited: false, fillPending: false } : { fillPending: false });
        }
    }, [update, model_id, defaultTask, settings.modelId, settings.fillPending, task]);

    // A model trained on a fixed set of tasks only takes one of them.
    const tasks = state?.model?.tasks ?? [];
    const selectedTask = tasks.length > 0 && !tasks.includes(task) ? tasks[0] : task;

    // Keep the one shown as the task, so a free-text model loaded next starts from what ran,
    // unless the operator set a task.
    useEffect(() => {
        if (selectedTask !== settings.task && !settings.taskEdited) {
            update({ task: selectedTask });
        }
    }, [selectedTask, settings.task, settings.taskEdited, update]);

    const isRunning = state?.control?.type === 'model';
    const isRecording = state?.dataset?.is_recording ?? false;
    const isLocked = isRunning || isRecording || isPending || isLoading || pendingPart !== null;
    const canRun =
        selectedMode === 'inference' &&
        state?.environment != null &&
        failureOf(statuses, 'environment') === null &&
        state.model != null &&
        failureOf(statuses, 'model') === null &&
        !isLocked;

    const play = () => {
        if (!canRun) return;
        const control: SchemaModelControlConfig = {
            type: 'model',
            task: selectedTask,
            hz,
            execution: { mode: executionMode, request_threshold: threshold },
            // Ease onto model actions instead of jumping from the follower's current position.
            grace_s: 3,
        };
        void run({ command: 'set_control', control, reject_open_episode: true }, 'Could not run the model.');
    };
    const stop = () => {
        if (isRunning && !isPending && !isRecording)
            void run({ command: 'set_control', control: null, reject_open_episode: true }, 'Could not stop the model.');
    };

    return {
        task,
        setTask: (value: string) => update({ task: value, taskEdited: true }),
        tasks,
        selectedTask,
        executionMode,
        setExecutionMode: (value: SchemaExecutionConfig['mode']) => update({ mode: value }),
        threshold,
        setThreshold: (value: number) => update({ threshold: value }),
        hz,
        setHz: (value: number) => update({ hz: value }),
        isRunning,
        isRecording,
        isLocked,
        isPending,
        canRun,
        play,
        stop,
    };
};

const InferenceContext = createContext<ReturnType<typeof useInferenceState> | null>(null);

export const InferenceProvider = ({ children }: { children: ReactNode }) => {
    const value = useInferenceState();
    return <InferenceContext.Provider value={value}>{children}</InferenceContext.Provider>;
};

const useInference = () => {
    const value = useContext(InferenceContext);
    if (value === null) throw new Error('useInference must be used within an InferenceProvider');
    return value;
};

export const InferenceModelSummary = ({
    model,
    isPending,
    error,
}: {
    model: SchemaSessionModel;
    isPending: boolean;
    error: string | null;
}) => {
    const info = INFERENCE_BACKENDS[model.backend];
    const Logo = info?.logo;
    return (
        <div className={settingsClasses.modelSummary} data-error={error != null || undefined}>
            {Logo && (
                <span className={settingsClasses.backendLogo} aria-hidden='true'>
                    <Logo />
                </span>
            )}
            <PartRow
                label='Model'
                name={model.name}
                detail={`${info?.label ?? model.backend} · ${model.variant ?? 'original'} · ${model.device}`}
                error={error}
                isPending={isPending}
            />
        </div>
    );
};

/** Settings stay visible while the selected mode determines the toolbar's primary action. */
export const InferenceMode = () => {
    const {
        task,
        setTask,
        tasks,
        selectedTask,
        executionMode,
        setExecutionMode,
        hz,
        setHz,
        threshold,
        setThreshold,
        isLocked,
    } = useInference();
    return (
        <Flex direction='column' gap='size-150'>
            <div data-mode-interactive>
                {tasks.length > 0 ? (
                    <Picker
                        label='Task'
                        width='100%'
                        items={tasks.map((value) => ({ id: value }))}
                        selectedKey={selectedTask}
                        onSelectionChange={(key) => key !== null && setTask(String(key))}
                        isDisabled={isLocked}
                    >
                        {(item) => <Item key={item.id}>{item.id}</Item>}
                    </Picker>
                ) : (
                    <TextArea label='Task' width='100%' value={task} onChange={setTask} isReadOnly={isLocked} />
                )}
            </div>
            <div data-mode-interactive>
                <RadioGroup
                    label='Execution'
                    orientation='horizontal'
                    width='100%'
                    value={executionMode}
                    onChange={(value) => setExecutionMode(value as SchemaExecutionConfig['mode'])}
                    isDisabled={isLocked}
                >
                    {EXECUTION_MODES.map((item) => (
                        <Radio key={item.key} value={item.key}>
                            {item.label}
                        </Radio>
                    ))}
                </RadioGroup>
            </div>
            <div data-mode-interactive>
                <Disclosure isQuiet UNSAFE_className={settingsClasses.disclosure}>
                    <DisclosureTitle UNSAFE_className={settingsClasses.disclosureTitle}>
                        <Flex alignItems='center' gap='size-100'>
                            <Text UNSAFE_className={settingsClasses.disclosureText}>Execution settings</Text>
                            <Text UNSAFE_className={settingsClasses.hint}>
                                {hz} Hz · {Math.round(threshold * 100)}%
                            </Text>
                        </Flex>
                    </DisclosureTitle>
                    <DisclosurePanel
                        UNSAFE_className={settingsClasses.disclosurePanel}
                        UNSAFE_style={{ paddingBlock: 0, paddingInline: 0 }}
                    >
                        <Flex direction='column' gap='size-100'>
                            <Slider
                                label='Action rate'
                                width='100%'
                                minValue={HZ_RANGE.min}
                                maxValue={HZ_RANGE.max}
                                step={HZ_RANGE.step}
                                value={hz}
                                onChange={setHz}
                                getValueLabel={(value) => `${value} Hz`}
                                isDisabled={isLocked}
                            />
                            <Flex direction='column' gap='size-50'>
                                <Slider
                                    label='Request threshold'
                                    width='100%'
                                    minValue={THRESHOLD_RANGE.min}
                                    maxValue={THRESHOLD_RANGE.max}
                                    step={THRESHOLD_RANGE.step}
                                    value={threshold}
                                    onChange={setThreshold}
                                    formatOptions={{ style: 'percent' }}
                                    isDisabled={isLocked}
                                />
                                <Text UNSAFE_className={settingsClasses.guidance}>
                                    Request the next action chunk when this fraction remains.
                                </Text>
                            </Flex>
                        </Flex>
                    </DisclosurePanel>
                </Disclosure>
            </div>
        </Flex>
    );
};

export const InferenceToolbar = ({ backButton }: { backButton: ReactNode }) => {
    const { state } = useRuntimeSession();
    const { isRunning, isRecording, isPending, canRun, play, stop } = useInference();
    return (
        <div className={classes.toolbar} role='region' aria-label='Inference controls'>
            {backButton}
            <div className={classes.toolbarStatus} role='status'>
                <div className={classes.statusCopy}>
                    <strong>{isRunning ? 'Running model' : 'Model inference'}</strong>
                    <span className={classes.hint}>
                        {state?.model?.name ?? 'Choose a trained model in Session setup to begin.'}
                    </span>
                </div>
            </div>
            {isRunning ? (
                <Button variant='secondary' isPending={isPending} isDisabled={isRecording} onPress={stop}>
                    Stop model
                </Button>
            ) : (
                <Button variant='accent' isPending={isPending} isDisabled={!canRun} onPress={play}>
                    Run model
                </Button>
            )}
        </div>
    );
};
