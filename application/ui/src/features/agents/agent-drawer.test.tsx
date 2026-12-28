import { rs } from '@rstest/core';
import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { http } from '../../api/utils';
import { server } from '../../msw-node-setup';
import { getMockedUserSettings } from '../../test-utils/mocks/mock-settings';
import { render } from '../../test-utils/render';
import { AgentDrawer } from './agent-drawer';

const mockSendJsonMessage = rs.fn();

rs.mock('react-use-websocket', () => ({
    default: rs.fn(() => ({ sendJsonMessage: mockSendJsonMessage, readyState: 1 })),
    ReadyState: { OPEN: 1 },
}));

const PROJECT_ID = 'project-123';

describe('AgentDrawer', () => {
    beforeEach(() => {
        mockSendJsonMessage.mockReset();
        server.use(http.get('/api/projects/{project_id}/agents/sessions', () => HttpResponse.json([])));
    });

    it('shows available model, lets user switch model, and lists/resumes previous sessions', async () => {
        let lastCreateBody: Record<string, unknown> | null = null;

        server.use(
            http.get('/api/agents', () =>
                HttpResponse.json([
                    {
                        id: 'opencode',
                        name: 'OpenCode',
                        description: 'Open-source coding agent',
                        command: 'opencode acp',
                        status: 'available',
                        status_detail: '/usr/local/bin/opencode',
                        enabled: true,
                    },
                ])
            ),
            http.get('/api/projects/{project_id}/agents/previous-sessions', () =>
                HttpResponse.json([
                    {
                        session_id: 'prev-1',
                        agent_id: 'opencode',
                        title: 'Debug SO-101 USB port',
                        updated_at: '2026-12-27T18:00:00Z',
                        cwd: '/tmp/workspace',
                    },
                ])
            ),
            http.post('/api/projects/{project_id}/agents/sessions', async ({ request }) => {
                lastCreateBody = (await request.json()) as Record<string, unknown>;
                return HttpResponse.json(
                    {
                        id: 'sess-1',
                        project_id: PROJECT_ID,
                        agent_id: 'opencode',
                        agent_name: 'OpenCode',
                        acp_session_id: 'prev-1',
                        cwd: '/tmp/workspace',
                        status: 'ready',
                        created_at: '2026-12-27T00:00:00Z',
                        config_options: [
                            {
                                id: 'model',
                                name: 'Model',
                                category: 'model',
                                current_value: 'model-a',
                                options: [
                                    { value: 'model-a', name: 'Model A' },
                                    { value: 'model-b', name: 'Model B' },
                                ],
                            },
                        ],
                    },
                    { status: 201 }
                );
            })
        );

        const user = userEvent.setup();
        render(<AgentDrawer projectId={PROJECT_ID} onClose={() => undefined} />, {
            route: `/projects/${PROJECT_ID}/robots`,
            path: '/projects/:project_id/robots',
        });

        expect(await screen.findByText('Debug SO-101 USB port')).toBeInTheDocument();

        await user.click(screen.getByRole('button', { name: 'Resume Debug SO-101 USB port' }));
        expect(lastCreateBody).toEqual({ agent_id: 'opencode', resume_session_id: 'prev-1' });

        const modelSelect = await screen.findByLabelText('Model');
        expect(modelSelect).toHaveValue('model-a');

        await user.selectOptions(modelSelect, 'model-b');
        expect(modelSelect).toHaveValue('model-b');
        expect(mockSendJsonMessage).toHaveBeenCalledWith({
            type: 'set_config_option',
            config_id: 'model',
            value: 'model-b',
        });
    });

    it('shows a spinner only on the resumed session and deletes a session via the overflow menu', async () => {
        let deletedSessionId: string | null = null;
        const deferred: { resolve: () => void } = { resolve: () => undefined };

        server.use(
            http.get('/api/agents', () =>
                HttpResponse.json([
                    {
                        id: 'opencode',
                        name: 'OpenCode',
                        description: 'Open-source coding agent',
                        command: 'opencode acp',
                        status: 'available',
                        status_detail: '/usr/local/bin/opencode',
                        enabled: true,
                    },
                ])
            ),
            http.get('/api/projects/{project_id}/agents/previous-sessions', () =>
                HttpResponse.json([
                    {
                        session_id: 'prev-1',
                        agent_id: 'opencode',
                        title: 'First session',
                        cwd: '/tmp/workspace',
                    },
                    {
                        session_id: 'prev-2',
                        agent_id: 'opencode',
                        title: 'Second session',
                        cwd: '/tmp/workspace',
                    },
                ])
            ),
            http.delete('/api/projects/{project_id}/agents/previous-sessions/{acp_session_id}', ({ params }) => {
                deletedSessionId = params.acp_session_id;
                return new HttpResponse(null, { status: 204 });
            }),
            http.post('/api/projects/{project_id}/agents/sessions', async () => {
                await new Promise<void>((resolve) => {
                    deferred.resolve = resolve;
                });
                return HttpResponse.json(
                    {
                        id: 'sess-1',
                        project_id: PROJECT_ID,
                        agent_id: 'opencode',
                        agent_name: 'OpenCode',
                        acp_session_id: 'prev-1',
                        cwd: '/tmp/workspace',
                        status: 'ready',
                        created_at: '2026-12-27T00:00:00Z',
                        config_options: [],
                    },
                    { status: 201 }
                );
            })
        );

        const user = userEvent.setup();
        render(<AgentDrawer projectId={PROJECT_ID} onClose={() => undefined} />, {
            route: `/projects/${PROJECT_ID}/robots`,
            path: '/projects/:project_id/robots',
        });

        expect(await screen.findByText('First session')).toBeInTheDocument();

        await user.click(screen.getByRole('button', { name: 'Session options for Second session' }));
        await user.click(await screen.findByRole('menuitem', { name: 'Delete' }));
        expect(deletedSessionId).toBe('prev-2');

        await user.click(screen.getByRole('button', { name: 'Resume First session' }));
        expect(await screen.findByLabelText('Resuming First session')).toBeInTheDocument();
        expect(screen.queryByLabelText('Resuming Second session')).not.toBeInTheDocument();

        deferred.resolve();
        expect(await screen.findByLabelText(/agent prompt/i)).toBeInTheDocument();
    });

    it('lets user switch between enabled agents and starts the chosen agent', async () => {
        let lastCreateBody: Record<string, unknown> | null = null;

        server.use(
            http.get('/api/agents', () =>
                HttpResponse.json([
                    {
                        id: 'opencode',
                        name: 'OpenCode',
                        description: 'OpenCode ACP agent',
                        command: 'opencode acp',
                        status: 'available',
                        status_detail: '/usr/local/bin/opencode',
                        enabled: true,
                    },
                    {
                        id: 'claude-code',
                        name: 'Claude Code',
                        description: 'Claude Code ACP adapter',
                        command: 'npx -y @agentclientprotocol/claude-agent-acp',
                        status: 'available',
                        status_detail: '/usr/local/bin/npx',
                        enabled: true,
                    },
                    {
                        id: 'pi',
                        name: 'Pi',
                        description: 'Pi ACP adapter',
                        command: 'npx -y pi-acp',
                        status: 'available',
                        status_detail: '/usr/local/bin/npx',
                        enabled: false,
                    },
                ])
            ),
            http.get('/api/projects/{project_id}/agents/previous-sessions', () => HttpResponse.json([])),
            http.post('/api/projects/{project_id}/agents/sessions', async ({ request }) => {
                lastCreateBody = (await request.json()) as Record<string, unknown>;
                return HttpResponse.json(
                    {
                        id: 'sess-claude',
                        project_id: PROJECT_ID,
                        agent_id: 'claude-code',
                        agent_name: 'Claude Code',
                        acp_session_id: 'claude-1',
                        cwd: '/tmp/workspace',
                        status: 'ready',
                        created_at: '2026-12-27T00:00:00Z',
                        config_options: [],
                    },
                    { status: 201 }
                );
            })
        );

        const user = userEvent.setup();
        render(<AgentDrawer projectId={PROJECT_ID} onClose={() => undefined} />, {
            route: `/projects/${PROJECT_ID}/robots`,
            path: '/projects/:project_id/robots',
        });

        const agentSelect = await screen.findByLabelText('Agent');
        // Pi is disabled so only OpenCode and Claude Code appear in the dropdown
        expect(screen.queryByRole('option', { name: 'Pi' })).not.toBeInTheDocument();

        await user.selectOptions(agentSelect, 'claude-code');
        await user.click(screen.getByRole('button', { name: /start claude code session/i }));
        expect(lastCreateBody).toEqual({ agent_id: 'claude-code' });
        expect(await screen.findByLabelText(/agent prompt/i)).toBeInTheDocument();
    });

    it('shows the integrations panel when no agents are enabled and saves OVMS assistant settings', async () => {
        let lastPatchBody: Record<string, unknown> | null = null;

        server.use(
            http.get('/api/agents', () =>
                HttpResponse.json([
                    {
                        id: 'studio-assistant',
                        name: 'Studio Assistant (Built-in)',
                        description: 'Built-in fallback ACP agent',
                        command: 'python -m agents.builtin_agent',
                        status: 'available',
                        status_detail: '/usr/bin/python',
                        enabled: false,
                    },
                    {
                        id: 'opencode',
                        name: 'OpenCode',
                        description: 'OpenCode ACP agent',
                        command: 'opencode acp',
                        status: 'available',
                        status_detail: '/usr/local/bin/opencode',
                        enabled: false,
                    },
                ])
            ),
            http.get('/api/settings', () => HttpResponse.json(getMockedUserSettings())),
            http.patch('/api/settings', async ({ request }) => {
                lastPatchBody = (await request.json()) as Record<string, unknown>;
                return HttpResponse.json(
                    getMockedUserSettings({
                        agents: {
                            enabled_agents: ['studio-assistant'],
                            assistant: {
                                base_url: 'http://127.0.0.1:8000/v3',
                                api_key: null,
                                model: 'OpenVINO/Qwen3-4B-int4-ov',
                            },
                        },
                    })
                );
            })
        );

        const user = userEvent.setup();
        render(<AgentDrawer projectId={PROJECT_ID} onClose={() => undefined} />, {
            route: `/projects/${PROJECT_ID}/robots`,
            path: '/projects/:project_id/robots',
        });

        expect(await screen.findByText('Agent integrations')).toBeInTheDocument();
        expect(screen.getByLabelText('Base URL')).toHaveValue('http://127.0.0.1:8000/v3');
        expect(screen.getByLabelText('Default model')).toHaveValue('OpenVINO/Qwen3-4B-int4-ov');
        expect(screen.getByText(/How to run Qwen3-4B locally with OpenVINO Model Server/i)).toBeInTheDocument();

        await user.click(screen.getByRole('button', { name: /save assistant settings/i }));
        expect(lastPatchBody).toEqual({
            agents: {
                enabled_agents: ['studio-assistant'],
                assistant: {
                    base_url: 'http://127.0.0.1:8000/v3',
                    model: 'OpenVINO/Qwen3-4B-int4-ov',
                },
            },
        });
    });

    it('auto-reattaches to an already-running session when the drawer opens', async () => {
        server.use(
            http.get('/api/agents', () =>
                HttpResponse.json([
                    {
                        id: 'opencode',
                        name: 'OpenCode',
                        description: 'OpenCode ACP agent',
                        command: 'opencode acp',
                        status: 'available',
                        status_detail: '/usr/local/bin/opencode',
                        enabled: true,
                    },
                ])
            ),
            http.get('/api/projects/{project_id}/agents/sessions', () =>
                HttpResponse.json([
                    {
                        id: 'live-sess-1',
                        project_id: PROJECT_ID,
                        agent_id: 'opencode',
                        agent_name: 'OpenCode',
                        acp_session_id: 'acp-live-1',
                        cwd: '/tmp/workspace',
                        status: 'ready',
                        created_at: '2026-12-27T00:00:00Z',
                        config_options: [],
                    },
                ])
            )
        );

        render(<AgentDrawer projectId={PROJECT_ID} onClose={() => undefined} />, {
            route: `/projects/${PROJECT_ID}/robots`,
            path: '/projects/:project_id/robots',
        });

        expect(await screen.findByLabelText(/agent prompt/i)).toBeInTheDocument();
        expect(screen.getByText(/Agent \(OpenCode\)/i)).toBeInTheDocument();
    });

    it('works outside a project with global endpoints and context-aware starter prompts', async () => {
        server.use(
            http.get('/api/agents', () =>
                HttpResponse.json([
                    {
                        id: 'opencode',
                        name: 'OpenCode',
                        description: 'OpenCode ACP agent',
                        command: 'opencode acp',
                        status: 'available',
                        status_detail: '/usr/local/bin/opencode',
                        enabled: true,
                    },
                ])
            ),
            http.get('/api/agents/sessions', () => HttpResponse.json([])),
            http.get('/api/agents/previous-sessions', () => HttpResponse.json([])),
            http.post('/api/agents/sessions', () =>
                HttpResponse.json(
                    {
                        id: 'global-sess-1',
                        project_id: null,
                        agent_id: 'opencode',
                        agent_name: 'OpenCode',
                        acp_session_id: 'acp-global-1',
                        cwd: '/tmp/workspace',
                        status: 'ready',
                        created_at: '2026-12-27T00:00:00Z',
                        config_options: [],
                    },
                    { status: 201 }
                )
            )
        );

        const user = userEvent.setup();
        render(<AgentDrawer onClose={() => undefined} />, {
            route: '/projects',
            path: '/projects',
        });

        await user.click(await screen.findByRole('button', { name: /start opencode session/i }));

        const starterChip = await screen.findByRole('button', {
            name: /help me set up a new project for my robot and cameras/i,
        });
        await user.click(starterChip);

        expect(mockSendJsonMessage).toHaveBeenCalledWith({
            type: 'set_context',
            project_id: null,
            page: '/projects',
        });
        expect(mockSendJsonMessage).toHaveBeenCalledWith({
            type: 'prompt',
            text: 'Help me set up a new project for my robot and cameras',
            context: { page: '/projects' },
        });
    });

    it('shows a diagnostic message when an enabled agent binary is missing', async () => {
        server.use(
            http.get('/api/agents', () =>
                HttpResponse.json([
                    {
                        id: 'opencode',
                        name: 'OpenCode',
                        description: 'Open-source coding agent',
                        command: 'opencode acp',
                        status: 'missing_binary',
                        status_detail: "Executable 'opencode' was not found on PATH.",
                        enabled: true,
                    },
                ])
            )
        );

        render(<AgentDrawer projectId={PROJECT_ID} onClose={() => undefined} />, {
            route: `/projects/${PROJECT_ID}/robots`,
            path: '/projects/:project_id/robots',
        });

        expect(await screen.findByText(/Executable 'opencode' was not found on PATH/i)).toBeInTheDocument();
    });
});
