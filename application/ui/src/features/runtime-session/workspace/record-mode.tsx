import { createContext, ReactNode, useContext, useEffect, useState } from 'react';

import { Button, Flex, Item, Keyboard, Picker, Slider, Text, toast } from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { SchemaRobotSimulation, SchemaSessionDataset, SchemaSessionEnvironment } from '../../../api/openapi-spec';
import { formatKeyCombo, getEffectiveBindings } from '../../hotkeys/key-combo';
import { useHotkey } from '../../hotkeys/use-hotkey';
import { useProjectId } from '../../projects/use-project';
import { AUTOPILOT_LABEL } from '../../robots/environment-form/robot-form';
import { AutomaticRecording, isAutopilotRecording } from '../../simulation/automatic-recording';
import { AutopilotStatus } from '../../simulation/autopilot-status';
import { useRobotSimulationLaunch } from '../../simulation/robot-simulation';
import { useRobotSimulation } from '../../simulation/use-robot-simulation';
import { ERROR_TOAST, failureOf, savedEnvironmentDraft, useRuntimeSession } from '../runtime-session-provider';
import { CurrentTaskPicker } from './current-task-picker';
import { usePartControls } from './part-controls';
import { useSessionMode } from './session-mode';

import classes from './record-mode.module.css';

const RecordingTimer = () => {
    const [seconds, setSeconds] = useState(0);

    useEffect(() => {
        const started = Date.now();
        const timer = window.setInterval(() => setSeconds(Math.floor((Date.now() - started) / 1000)), 1000);
        return () => window.clearInterval(timer);
    }, []);

    const minutes = Math.floor(seconds / 60)
        .toString()
        .padStart(2, '0');
    const remaining = (seconds % 60).toString().padStart(2, '0');

    return (
        <span className={classes.timer} aria-label='Elapsed recording time'>
            {minutes}:{remaining}
        </span>
    );
};

/** Shared by the task editor, toolbar and a single set of keyboard shortcuts. */
const useRecordingState = () => {
    const { state, statuses, isLoading } = useRuntimeSession();
    const { mode, isPending, run } = useSessionMode();
    const { pendingPart } = usePartControls();
    const dataset = state?.dataset;
    const { data: savedDataset, isPending: isTaskLoading } = $api.useQuery(
        'get',
        '/api/dataset/{dataset_id}',
        { params: { path: { dataset_id: dataset?.dataset_id ?? '' } } },
        { enabled: dataset != null }
    );
    const [task, setTask] = useState('');
    const [savedTasks, setSavedTasks] = useState<Record<string, string[]>>({});
    const defaultTask = savedDataset?.default_task ?? '';

    useEffect(() => setTask(defaultTask), [defaultTask, dataset?.dataset_id]);

    const { data: settings } = $api.useSuspenseQuery('get', '/api/settings');
    const bindings = getEffectiveBindings(settings.hotkeys.bindings);
    const isRecording = dataset?.is_recording ?? false;
    // With the autopilot leading, the simulation starts and ends the episodes: no manual ones.
    const autopilot = state?.environment?.autopilot === true;
    const isReady =
        state?.environment != null &&
        failureOf(statuses, 'environment') === null &&
        dataset != null &&
        failureOf(statuses, 'dataset') === null;
    const isPrepared = mode === 'record' && isReady && !isPending && !isLoading && pendingPart === null;
    const canRecord = isPrepared && !autopilot;
    const canStart = canRecord && !isRecording && !isTaskLoading && task.trim() !== '';

    const start = () => {
        if (canStart) void run({ command: 'start_episode', task: task.trim() });
    };
    // Saving/discarding stays available if a device fails during an episode.
    const save = () => {
        if (isRecording && !isPending) {
            void run({ command: 'save_episode' }).then((ack) => {
                if (ack?.ok && dataset != null && task.trim() !== '') {
                    // The episodes endpoint does not include this session until the dataset is closed.
                    setSavedTasks((previous) => ({
                        ...previous,
                        [dataset.dataset_id]: [
                            task.trim(),
                            ...(previous[dataset.dataset_id] ?? []).filter((saved) => saved !== task.trim()),
                        ],
                    }));
                }
            });
        }
    };
    const discard = () => {
        if (isRecording && !isPending) void run({ command: 'discard_episode' });
    };

    useHotkey(bindings['recording.start_episode'], start, canStart);
    useHotkey(bindings['recording.accept_episode'], save, !autopilot && isRecording && !isPending);
    useHotkey(bindings['recording.discard_episode'], discard, !autopilot && isRecording && !isPending);

    return {
        task,
        setTask,
        isRecording,
        isPending,
        autopilot,
        canStart,
        isPrepared,
        bindings,
        start,
        save,
        discard,
        run,
        recentTasks: savedTasks[dataset?.dataset_id ?? ''] ?? [],
    };
};

const RecordingContext = createContext<ReturnType<typeof useRecordingState> | null>(null);

export const RecordingProvider = ({ children }: { children: ReactNode }) => {
    const recording = useRecordingState();
    return <RecordingContext.Provider value={recording}>{children}</RecordingContext.Provider>;
};

const useRecording = () => {
    const recording = useContext(RecordingContext);
    if (recording === null) throw new Error('useRecording must be used within a RecordingProvider');
    return recording;
};

/** The rate is editable only until the dataset has its first episode; ``isLocked`` while the autopilot records. */
const RecordingRate = ({ dataset, isLocked = false }: { dataset: SchemaSessionDataset; isLocked?: boolean }) => {
    const { statuses, isLoading } = useRuntimeSession();
    const { run, isPending } = useRecording();
    const { pendingPart } = usePartControls();
    const [fps, setFps] = useState(dataset.fps);
    useEffect(() => setFps(dataset.fps), [dataset.fps]);

    const reload = async (value: number) => {
        if (value === dataset.fps) return;
        const ack = await run({ command: 'load_dataset', dataset_id: dataset.dataset_id, fps: value });
        if (!ack?.ok) setFps(dataset.fps);
    };

    return (
        <div data-mode-interactive>
            <Flex direction='column' gap='size-50'>
                <Slider
                    label='Recording rate'
                    value={fps}
                    onChange={setFps}
                    onChangeEnd={(value) => void reload(value)}
                    minValue={10}
                    maxValue={100}
                    step={5}
                    getValueLabel={(value) => `${value} fps`}
                    width='100%'
                    isDisabled={
                        isLocked ||
                        dataset.is_recording ||
                        isPending ||
                        isLoading ||
                        pendingPart !== null ||
                        failureOf(statuses, 'environment') !== null
                    }
                />
                <Text UNSAFE_className={classes.hint}>Locks after your first saved episode.</Text>
            </Flex>
        </div>
    );
};

/**
 * Who leads a simulated follower in this session: the saved environment's teleoperator, or the
 * simulation's autopilot, without editing the saved environment. Choosing loads the environment again.
 */
const TeleoperatorChoice = ({ environment }: { environment: SchemaSessionEnvironment }) => {
    const { project_id } = useProjectId();
    const { state, send } = useRuntimeSession();
    const [isPending, setIsPending] = useState(false);
    const { data: robots } = $api.useSuspenseQuery('get', '/api/projects/{project_id}/robots', {
        params: { path: { project_id } },
    });
    const { data: environments = [] } = $api.useQuery('get', '/api/projects/{project_id}/environments', {
        params: { path: { project_id } },
    });
    const follower = robots.find(({ id }) => id === environment.robot_id);
    const isSimulated = useRobotSimulationLaunch(follower?.type ?? '') !== null;
    const saved = environments.find(({ id }) => id === environment.environment_id);
    const savedTeleoperator = saved?.robots?.find(({ robot_id }) => robot_id === environment.robot_id)?.tele_operator;

    // An environment saved with the autopilot has nothing else to offer.
    if (
        !isSimulated ||
        saved === undefined ||
        savedTeleoperator === undefined ||
        savedTeleoperator.type === 'autopilot'
    ) {
        return null;
    }
    const savedLabel =
        savedTeleoperator.type === 'robot'
            ? (robots.find(({ id }) => id === savedTeleoperator.robot_id)?.name ?? 'Leader arm')
            : 'None';

    const choose = async (autopilot: boolean) => {
        setIsPending(true);
        try {
            const ack = await send({
                command: 'load_environment',
                environment: savedEnvironmentDraft(saved, autopilot),
                unload_incompatible: false,
            });
            if (!ack.ok) {
                toast.negative(ack.error?.message ?? 'Could not change the teleoperator.', ERROR_TOAST);
            }
        } finally {
            setIsPending(false);
        }
    };

    return (
        <Picker
            label='Teleoperator'
            width='100%'
            selectedKey={environment.autopilot ? 'autopilot' : 'saved'}
            onSelectionChange={(key) => {
                if (key !== null && (key === 'autopilot') !== environment.autopilot) {
                    void choose(key === 'autopilot');
                }
            }}
            // Loading the environment again stops teleop and automatic recording, and would discard the
            // episode being recorded.
            isDisabled={isPending || state?.dataset?.is_recording || isAutopilotRecording(state?.autopilot_recording)}
        >
            <Item key='saved'>{savedLabel}</Item>
            <Item key='autopilot'>{AUTOPILOT_LABEL}</Item>
        </Picker>
    );
};

/** Why the follower's simulation cannot record automatically now, as it last reported; '' while unknown. */
export const autopilotRecordingUnavailable = (simulation: SchemaRobotSimulation | undefined): string | null => {
    if (simulation === undefined) {
        return '';
    }
    if (!simulation.running) {
        return 'Start the simulation from Studio to record automatically.';
    }
    if (simulation.started_by !== 'studio') {
        return 'Automatic recording records only a simulation Studio started: start it from Studio.';
    }
    if (simulation.autopilot_support == null) {
        return 'This simulation cannot record automatically: update its plugin.';
    }
    if (!simulation.autopilot_support.supported) {
        return simulation.autopilot_support.reason ?? 'This scene cannot record automatically.';
    }
    return null;
};

/** With the autopilot leading, recording is automatic: the session asks the simulation for each episode. */
const AutopilotRecording = ({ robot_id, canRecord }: { robot_id: string; canRecord: boolean }) => {
    const { state, send } = useRuntimeSession();
    const { project_id } = useProjectId();
    const { data: simulation } = useRobotSimulation(project_id, robot_id);
    return (
        <AutomaticRecording
            state={state}
            send={send}
            canRecord={canRecord}
            options={simulation?.autopilot_support?.options ?? null}
            unavailable={autopilotRecordingUnavailable(simulation)}
        />
    );
};

export const RecordingToolbar = ({ backButton }: { backButton: ReactNode }) => {
    const { state, statuses, isLoading } = useRuntimeSession();
    const { task, isRecording, isPending, autopilot, canStart, bindings, start, save, discard } = useRecording();
    const recordingAutomatically = isAutopilotRecording(state?.autopilot_recording);
    const getHint = () => {
        if (isLoading) return 'Preparing the session…';
        if (state?.environment == null || failureOf(statuses, 'environment') !== null) {
            return 'Load a working environment to record episodes';
        }
        if (state.dataset == null) return 'Load a dataset to record episodes';
        if (failureOf(statuses, 'dataset') !== null) return 'Check the dataset in Session setup to continue';
        if (task.trim() === '') return 'Add a task to start recording';
        return 'Start an episode to capture the current task.';
    };

    // The simulation records the episodes itself: the manual controls stay in the recording panel.
    if (autopilot) {
        return (
            <div className={classes.toolbar} aria-label='Episode controls' role='region'>
                {backButton}
                <div className={classes.toolbarStatus} role='status'>
                    {recordingAutomatically && <span className={classes.recordingDot} aria-hidden='true' />}
                    <div className={classes.statusCopy}>
                        <strong>{recordingAutomatically ? 'Recording automatically' : 'Automatic recording'}</strong>
                        <span className={classes.hint}>
                            {recordingAutomatically
                                ? 'The simulation records the episodes: stop it in Session setup.'
                                : 'Start automatic recording in Session setup to have the simulation record.'}
                        </span>
                    </div>
                </div>
            </div>
        );
    }

    return (
        <div className={classes.toolbar} aria-label='Episode controls' role='region'>
            {backButton}
            <div className={classes.toolbarStatus} role='status'>
                {isRecording && <span className={classes.recordingDot} aria-hidden='true' />}
                <div className={classes.statusCopy}>
                    <strong>
                        {isRecording ? 'Recording episode' : canStart ? 'Ready to record' : 'Record an episode'}
                    </strong>
                    <span className={classes.hint}>
                        {isRecording ? 'Save this episode or discard it to try again.' : getHint()}
                    </span>
                </div>
                {isRecording && <RecordingTimer />}
            </div>
            <Flex gap='size-100' flexShrink={0} wrap>
                {isRecording ? (
                    <>
                        <Button variant='secondary' isDisabled={isPending} onPress={discard}>
                            <Text>Discard</Text>
                            <Keyboard UNSAFE_className={classes.hotkey}>
                                {formatKeyCombo(bindings['recording.discard_episode'])}
                            </Keyboard>
                        </Button>
                        <Button variant='accent' isPending={isPending} onPress={save}>
                            <Text>Save episode</Text>
                            <Keyboard UNSAFE_className={classes.hotkey}>
                                {formatKeyCombo(bindings['recording.accept_episode'])}
                            </Keyboard>
                        </Button>
                    </>
                ) : (
                    <Button variant='accent' isDisabled={!canStart} isPending={isPending} onPress={start}>
                        <Text>Start episode</Text>
                        <Keyboard UNSAFE_className={classes.hotkey}>
                            {formatKeyCombo(bindings['recording.start_episode'])}
                        </Keyboard>
                    </Button>
                )}
            </Flex>
        </div>
    );
};

export const DatasetRecordingSection = () => {
    const { state } = useRuntimeSession();
    const { task, setTask, isRecording, isPending, isPrepared, recentTasks } = useRecording();
    const dataset = state?.dataset;
    if (state == null || dataset == null) return null;
    const environment = state.environment ?? null;
    const autopilot = environment?.autopilot === true;
    const isRateFixed = dataset.fps_fixed || dataset.episodes_recorded > 0;
    const rate = isRateFixed ? null : (
        <RecordingRate
            key={dataset.dataset_id}
            dataset={dataset}
            isLocked={isAutopilotRecording(state.autopilot_recording)}
        />
    );

    return (
        <Flex direction='column' gap='size-150'>
            {environment !== null && <TeleoperatorChoice environment={environment} />}
            {rate}
            {autopilot && environment !== null ? (
                <>
                    <AutopilotStatus recording={state.autopilot_recording} />
                    <AutopilotRecording robot_id={environment.robot_id} canRecord={isPrepared} />
                </>
            ) : (
                <CurrentTaskPicker
                    dataset_id={dataset.dataset_id}
                    task={task}
                    onChange={setTask}
                    recentTasks={recentTasks}
                    isReadOnly={isRecording || isPending}
                />
            )}
        </Flex>
    );
};
