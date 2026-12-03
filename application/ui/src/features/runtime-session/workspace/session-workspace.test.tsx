import { ReactNode } from 'react';

import { rs } from '@rstest/core';
import { fireEvent, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { getMockedDataset } from '../../../test-utils/mocks/mock-dataset';
import { getMockedEpisodes } from '../../../test-utils/mocks/mock-episode';
import { getMockedModel } from '../../../test-utils/mocks/mock-model';
import {
    getMockedRuntimeSession,
    getMockedSessionDataset,
    getMockedSessionEnvironment,
} from '../../../test-utils/mocks/mock-runtime-session';
import { getMockedUserSettings } from '../../../test-utils/mocks/mock-settings';
import { render } from '../../../test-utils/render';
import { Statuses } from '../runtime-session-provider';
import * as actualProvider from '../runtime-session-provider' with { rstest: 'importActual' };
import { SessionWorkspace } from './session-workspace';

const send = rs.fn();
const act = rs.fn();
let state = getMockedRuntimeSession();
let statuses: Statuses = {};
let pendingPart: string | null = null;
let autopilotSupport: { supported: boolean; reason: string | null; options: string[] } = {
    supported: true,
    reason: null,
    options: ['max_attempts', 'recovery_fraction'],
};

rs.mock('../runtime-session-provider', () => ({
    ERROR_TOAST: {},
    useRuntimeSession: () => ({ state, statuses, send, isLoading: false }),
    failureOf: (values: Statuses, part: string) => (values[part]?.state === 'failed' ? values[part].error : null),
    savedEnvironmentDraft: actualProvider.savedEnvironmentDraft,
}));
rs.mock('../session-viewer', () => ({ SessionViewer: () => <div>Live camera views</div> }));
rs.mock('./part-controls', () => ({
    PartControlsProvider: ({ children }: { children: ReactNode }) => children,
    usePartControls: () => ({ pendingPart, act }),
}));

const SIMULATED_ROBOT_TYPE = 'MuJoCo_SO101_Follower';

const renderWorkspace = () =>
    render(<SessionWorkspace initialMode='record' cancelHref='/projects' />, {
        route: '/projects/project-1/datasets/dataset-1/record',
        path: '/projects/:project_id/datasets/:dataset_id/record',
    });

beforeEach(() => {
    state = getMockedRuntimeSession();
    statuses = {};
    pendingPart = null;
    autopilotSupport = { supported: true, reason: null, options: ['max_attempts', 'recovery_fraction'] };
    send.mockReset().mockResolvedValue({ ok: true });
    act.mockReset();
    server.use(
        http.get('/api/settings', () => HttpResponse.json(getMockedUserSettings())),
        http.get('/api/dataset/{dataset_id}/episodes', () => HttpResponse.json([])),
        http.get('/api/dataset/{dataset_id}', () =>
            HttpResponse.json(getMockedDataset({ default_task: 'Pick up the cube' }))
        ),
        http.get('/api/projects/{project_id}/models', () => HttpResponse.json([])),
        http.get('/api/robots/catalog', () =>
            HttpResponse.json([
                {
                    type: SIMULATED_ROBOT_TYPE,
                    display_name: 'MuJoCo SO101 Follower',
                    role: 'follower',
                    urdf_path: '',
                    package_map: {},
                    joint_map: {},
                    simulation: {
                        scenes: [{ id: 'conveyor', display_name: 'Conveyor', description: '' }],
                        default_scene: 'conveyor',
                    },
                },
            ] as never)
        ),
        http.get('/api/projects/{project_id}/robots', () =>
            HttpResponse.json([{ id: 'robot-1', name: 'Sim arm', type: SIMULATED_ROBOT_TYPE, payload: {} }] as never)
        ),
        http.get('/api/projects/{project_id}/environments', () =>
            HttpResponse.json([
                {
                    id: 'environment-1',
                    name: 'Workbench',
                    robots: [{ robot_id: 'robot-1', tele_operator: { type: 'none' } }],
                    cameras: [],
                },
            ] as never)
        ),
        http.get('/api/projects/{project_id}/robots/{robot_id}/simulation', () =>
            HttpResponse.json({
                running: true,
                started_by: 'studio',
                owner_name: 'arm',
                cameras: [],
                autopilot_support: autopilotSupport,
            } as never)
        )
    );
});

describe('SessionWorkspace', () => {
    it('keeps the setup panels without an introductory heading or description', async () => {
        renderWorkspace();
        const setup = await screen.findByRole('complementary', { name: 'Session setup' });
        expect(within(setup).queryByRole('heading', { name: 'Session setup' })).not.toBeInTheDocument();
        expect(
            within(setup).queryByText('Select a mode to record demonstrations or run a model.')
        ).not.toBeInTheDocument();
        for (const name of ['Environment', 'Recording', 'Inference']) {
            expect(within(setup).getByRole('region', { name })).toBeInTheDocument();
        }
    });

    it('opens device failures automatically and lets the header chevron hide them', async () => {
        statuses['environment/leader'] = {
            type: 'status',
            component: 'environment/leader',
            state: 'failed',
            error: 'Leader disconnected',
        };
        const user = userEvent.setup();
        renderWorkspace();
        const toggle = await screen.findByRole('button', { name: 'Hide device details' });
        expect(toggle).toHaveAttribute('aria-expanded', 'true');
        expect(screen.getByText('Leader disconnected')).toBeVisible();
        await user.click(toggle);
        expect(screen.getByRole('button', { name: 'Show device details' })).toHaveAttribute('aria-expanded', 'false');
        expect(screen.queryByText('Leader disconnected')).not.toBeInTheDocument();
    });

    it('shows the dataset total in the recording panel, including this session', async () => {
        state.dataset = getMockedSessionDataset({ episodes_recorded: 3 });
        server.use(http.get('/api/dataset/{dataset_id}/episodes', () => HttpResponse.json(getMockedEpisodes())));
        renderWorkspace();
        const recording = await screen.findByRole('region', { name: 'Recording' });
        expect(await within(recording).findByRole('group', { name: '5 episodes in dataset' })).toBeInTheDocument();
        expect(within(recording).getByRole('button', { name: 'Recording tips' })).toBeInTheDocument();
    });

    it('highlights a failed dataset and opens its error details', async () => {
        statuses.dataset = {
            type: 'status',
            component: 'dataset',
            state: 'failed',
            error: 'Could not open the dataset',
        };
        renderWorkspace();
        const recording = await screen.findByRole('region', { name: 'Recording' });
        expect(recording).toHaveAttribute('data-error', 'true');
        expect(within(recording).getByRole('button', { name: 'Error details' })).toHaveAttribute(
            'aria-expanded',
            'true'
        );
        expect(within(recording).getByText('Could not open the dataset')).toBeInTheDocument();
        expect(screen.getByRole('region', { name: 'Environment' })).not.toHaveAttribute('data-error');
    });

    it('shows a quiet inference placeholder when the project has no models', async () => {
        renderWorkspace();
        expect(await screen.findByText(/Once you train a model/)).toBeInTheDocument();
        expect(screen.queryByRole('button', { name: /Choose model/ })).not.toBeInTheDocument();
        expect(screen.getByRole('region', { name: 'Recording' })).toBeInTheDocument();
    });

    it('offers loading when the project has an exported model', async () => {
        server.use(
            http.get('/api/projects/{project_id}/models', () =>
                HttpResponse.json([getMockedModel({ available_backends: ['onnx'] })])
            )
        );
        renderWorkspace();
        const choose = await screen.findByRole('button', { name: 'Choose model…' });
        await waitFor(() => expect(choose).toBeEnabled());
        expect(screen.getByText('No model selected')).toBeInTheDocument();
        expect(screen.queryByText(/Once you train a model/)).not.toBeInTheDocument();
        await userEvent.setup().click(choose);
        expect(act).toHaveBeenCalledExactlyOnceWith('model', 'swap');
        expect(screen.getByRole('radio', { name: 'Recording' })).toBeChecked();
    });

    it('keeps the model prerequisite outside its disabled header action', async () => {
        state.environment = null;
        server.use(
            http.get('/api/projects/{project_id}/models', () =>
                HttpResponse.json([getMockedModel({ available_backends: ['onnx'] })])
            )
        );
        renderWorkspace();
        const inference = await screen.findByRole('region', { name: 'Inference' });
        const choose = await within(inference).findByRole('button', { name: 'Choose model…' });
        expect(choose).toBeDisabled();
        const guidance = within(inference).getByText('Connect an environment first');
        expect(guidance).toBeVisible();
        expect(choose).not.toContainElement(guidance);
        expect(within(inference).getByText('No model selected')).toHaveAttribute('data-empty', 'true');
    });

    it('shows preparation instead of a second model selector while loading', async () => {
        pendingPart = 'model';
        renderWorkspace();
        const inference = await screen.findByRole('region', { name: 'Inference' });
        expect(within(inference).getByRole('progressbar', { name: 'Preparing model' })).toBeInTheDocument();
        expect(within(inference).getByText('Preparing…')).toBeVisible();
        expect(within(inference).queryByRole('button', { name: 'Choose model…' })).not.toBeInTheDocument();
    });

    it('explains that an unexported model must be exported first', async () => {
        server.use(http.get('/api/projects/{project_id}/models', () => HttpResponse.json([getMockedModel()])));
        renderWorkspace();
        expect(await screen.findByText('Export a trained model to run it here.')).toBeInTheDocument();
        expect(screen.queryByRole('button', { name: /Choose model/ })).not.toBeInTheDocument();
    });

    it('starts with the task edited in the recording card', async () => {
        const user = userEvent.setup();
        renderWorkspace();
        const task = await screen.findByRole('textbox', { name: /Current task/ });
        await waitFor(() => expect(task).toHaveValue('Pick up the cube'));
        await user.clear(task);
        await user.type(task, 'Place the cube in the tray');
        await user.click(screen.getByRole('button', { name: /Start episode/ }));
        expect(send).toHaveBeenCalledExactlyOnceWith({ command: 'start_episode', task: 'Place the cube in the tray' });
    });

    it('registers just one start hotkey and ignores it while typing', async () => {
        renderWorkspace();
        const task = await screen.findByRole('textbox', { name: /Current task/ });
        await waitFor(() => expect(task).toHaveValue('Pick up the cube'));
        fireEvent.keyDown(task, { key: 'ArrowRight' });
        expect(send).not.toHaveBeenCalled();
        fireEvent.keyDown(window, { key: 'ArrowRight' });
        await waitFor(() =>
            expect(send).toHaveBeenCalledExactlyOnceWith({ command: 'start_episode', task: 'Pick up the cube' })
        );
    });

    it('does not start an episode with a whitespace-only task', async () => {
        const user = userEvent.setup();
        renderWorkspace();
        const task = await screen.findByRole('textbox', { name: /Current task/ });
        await waitFor(() => expect(task).toHaveValue('Pick up the cube'));
        await user.clear(task);
        await user.type(task, '   ');
        expect(screen.getByRole('button', { name: /Start episode/ })).toBeDisabled();
        fireEvent.keyDown(window, { key: 'ArrowRight' });
        expect(send).not.toHaveBeenCalled();
    });

    it('blocks starting when the environment has failed', async () => {
        statuses.environment = { type: 'status', component: 'environment', state: 'failed', error: 'Disconnected' };
        renderWorkspace();
        expect(await screen.findByRole('button', { name: /Start episode/ })).toBeDisabled();
        expect(screen.getByText('Load a working environment to record episodes')).toBeInTheDocument();
    });

    it('blocks starting while a resource is being replaced', async () => {
        pendingPart = 'model';
        renderWorkspace();
        const task = await screen.findByRole('textbox', { name: /Current task/ });
        await waitFor(() => expect(task).toHaveValue('Pick up the cube'));
        expect(screen.getByRole('button', { name: /Start episode/ })).toBeDisabled();
    });

    it('keeps save and discard available after a device fails during recording', async () => {
        state = getMockedRuntimeSession({ dataset: getMockedSessionDataset({ is_recording: true }) });
        statuses.environment = { type: 'status', component: 'environment', state: 'failed', error: 'Disconnected' };
        const user = userEvent.setup();
        renderWorkspace();
        expect(await screen.findByRole('button', { name: /Save episode/ })).toBeEnabled();
        expect(screen.getByRole('button', { name: /Discard/ })).toBeEnabled();
        expect(screen.getByRole('button', { name: 'dataset actions' })).toBeDisabled();
        expect(screen.getByRole('textbox', { name: /Current task/ })).toHaveAttribute('readonly');
        await user.click(screen.getByRole('button', { name: /Save episode/ }));
        expect(send).toHaveBeenCalledExactlyOnceWith({ command: 'save_episode' });
    });

    it('shows loaded model controls even if the model list is empty', async () => {
        state.model = {
            model_id: 'model-1',
            name: 'Cube policy',
            backend: 'onnx',
            device: 'cpu',
            variant: 'original',
            tasks: [],
        };
        server.use(
            http.get('/api/models/{model_id}', () =>
                HttpResponse.json({ model: getMockedModel({ dataset_id: null }), exports: [] })
            )
        );
        const user = userEvent.setup();
        renderWorkspace();
        const inference = await screen.findByRole('region', { name: 'Inference' });
        await user.click(within(inference).getByRole('radio', { name: 'Inference' }));
        expect(screen.getByRole('button', { name: 'Run model' })).toBeEnabled();
        expect(within(inference).queryByRole('slider')).not.toBeInTheDocument();
        await user.click(within(inference).getByRole('button', { name: /Execution settings/ }));
        expect(within(inference).getAllByRole('slider')).toHaveLength(2);
        await user.click(within(inference).getByRole('radio', { name: 'Asynchronous' }));
        expect(within(inference).getAllByRole('slider')).toHaveLength(2);
    });

    it('prevents starting model control during an episode', async () => {
        state = getMockedRuntimeSession({
            dataset: getMockedSessionDataset({ is_recording: true }),
            model: {
                model_id: 'model-1',
                name: 'Cube policy',
                backend: 'onnx',
                device: 'cpu',
                variant: 'original',
                tasks: [],
            },
        });
        renderWorkspace();
        expect(await screen.findByRole('radio', { name: 'Inference' })).toBeDisabled();
        expect(screen.queryByText(/before switching modes/)).not.toBeInTheDocument();
    });
});

const AUTOPILOT_RECORDING = {
    phase: 'recording' as const,
    message: '',
    task: 'Put the red cube in the blue bucket.',
    saved: 0,
    discarded: 0,
    discards: {},
    max_episodes: 0,
};

describe('SessionWorkspace with a simulated follower', () => {
    it('lets the autopilot lead this session without editing the saved environment', async () => {
        const user = userEvent.setup();
        renderWorkspace();

        await user.click(await screen.findByRole('button', { name: /Teleoperator/ }));
        await user.click(await screen.findByRole('option', { name: 'Autopilot (simulation)' }));

        await waitFor(() =>
            expect(send).toHaveBeenCalledWith({
                command: 'load_environment',
                environment: {
                    id: 'environment-1',
                    name: 'Workbench',
                    robots: [{ robot_id: 'robot-1', tele_operator: { type: 'autopilot' } }],
                    cameras: [],
                },
                unload_incompatible: false,
            })
        );
    });

    it('shows what the autopilot does while it leads, from the session', async () => {
        state = getMockedRuntimeSession({
            environment: getMockedSessionEnvironment({ autopilot: true, leader_id: 'autopilot-leader' }),
            dataset: getMockedSessionDataset({ is_recording: true }),
            autopilot_recording: AUTOPILOT_RECORDING,
        });
        renderWorkspace();

        expect(await screen.findByText('Autopilot: leading: Put the red cube in the blue bucket.')).toBeInTheDocument();
        // The simulation records the episodes: no manual ones, and teleoperation goes with the recording.
        expect(screen.queryByRole('switch', { name: 'Teleoperate' })).not.toBeInTheDocument();
        expect(screen.queryByRole('button', { name: /Start episode/ })).not.toBeInTheDocument();
    });

    it('shows no autopilot state for a leader arm', async () => {
        renderWorkspace();

        expect(await screen.findByRole('button', { name: /Teleoperator/ })).toBeInTheDocument();
        expect(screen.queryByText(/Autopilot:/)).not.toBeInTheDocument();
    });
});

describe('SessionWorkspace recording automatically', () => {
    it('starts and stops automatic recording on the session, with no relay', async () => {
        state = getMockedRuntimeSession({ environment: getMockedSessionEnvironment({ autopilot: true }) });
        const user = userEvent.setup();
        renderWorkspace();

        await user.click(await screen.findByRole('button', { name: 'Record automatically' }));

        await waitFor(() =>
            expect(send).toHaveBeenCalledWith({
                command: 'start_autopilot_recording',
                dataset_id: 'dataset-1',
                options: { max_episodes: 0, max_attempts: null, recovery_fraction: null },
            })
        );
        expect(send).not.toHaveBeenCalledWith(expect.objectContaining({ command: 'set_control' }));
    });

    it('shows the run, its discards and how to stop it while it runs', async () => {
        state = getMockedRuntimeSession({
            environment: getMockedSessionEnvironment({ autopilot: true }),
            dataset: getMockedSessionDataset({ is_recording: true }),
            autopilot_recording: {
                ...AUTOPILOT_RECORDING,
                saved: 2,
                discarded: 3,
                discards: { failure: 2, stale_stream: 1 },
                max_episodes: 5,
            },
        });
        const user = userEvent.setup();
        renderWorkspace();

        expect(await screen.findByText('Task: Put the red cube in the blue bucket.')).toBeInTheDocument();
        expect(
            screen.getByText('Saved 2 of 5, discarded 3 (2 failed, 1 a camera stopped sending)')
        ).toBeInTheDocument();
        expect(screen.queryByRole('button', { name: /Start episode/ })).not.toBeInTheDocument();
        expect(await screen.findByRole('button', { name: /Teleoperator/ })).toBeDisabled();

        await user.click(screen.getByRole('button', { name: 'Stop recording' }));
        await waitFor(() => expect(send).toHaveBeenCalledWith({ command: 'stop_autopilot_recording' }));
    });

    it('says why a run failed', async () => {
        state = getMockedRuntimeSession({
            environment: getMockedSessionEnvironment({ autopilot: true }),
            autopilot_recording: {
                phase: 'failed',
                message: 'No new samples from leader (0.61 s): the follower holds where it is.',
                saved: 1,
                discarded: 1,
                discards: { aborted: 1 },
                max_episodes: 0,
            },
        });
        renderWorkspace();

        expect(await screen.findByText('Failed')).toBeInTheDocument();
        expect(
            screen.getByText('No new samples from leader (0.61 s): the follower holds where it is.')
        ).toBeInTheDocument();
        expect(screen.getByText('Autopilot: off, it leads while you record automatically')).toBeInTheDocument();
        // Enabled once the simulation reports it can record.
        await waitFor(() => expect(screen.getByRole('button', { name: 'Record automatically' })).toBeEnabled());
    });

    it('does not offer to start where the simulation reports it cannot record', async () => {
        state = getMockedRuntimeSession({ environment: getMockedSessionEnvironment({ autopilot: true }) });
        autopilotSupport = {
            supported: false,
            reason: 'The native MuJoCo viewer is open: use the web viewer to record automatically.',
            options: [],
        };
        renderWorkspace();

        expect(await screen.findByText(/native MuJoCo viewer is open/)).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Record automatically' })).toBeDisabled();
    });

    it('offers no automatic recording for a leader arm', async () => {
        renderWorkspace();

        expect(await screen.findByRole('button', { name: /Start episode/ })).toBeInTheDocument();
        expect(screen.queryByRole('button', { name: 'Record automatically' })).not.toBeInTheDocument();
    });
});
