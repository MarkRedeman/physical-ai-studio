import { rs } from '@rstest/core';
import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { http } from '../../api/utils';
import { server } from '../../msw-node-setup';
import { render } from '../../test-utils/render';
import { AgentDrawer } from './agent-drawer';

rs.mock('react-use-websocket', () => ({
    default: rs.fn(() => ({ sendJsonMessage: rs.fn(), readyState: 1 })),
    ReadyState: { OPEN: 1 },
}));

const PROJECT_ID = 'project-123';

describe('AgentDrawer', () => {
    it('shows a start button when OpenCode is available and starts a session', async () => {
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
                    },
                ])
            ),
            http.post('/api/projects/{project_id}/agents/sessions', () =>
                HttpResponse.json(
                    {
                        id: 'sess-1',
                        project_id: PROJECT_ID,
                        agent_id: 'opencode',
                        agent_name: 'OpenCode',
                        acp_session_id: 'acp-1',
                        cwd: '/tmp/workspace',
                        status: 'ready',
                        created_at: '2026-12-27T00:00:00Z',
                    },
                    { status: 201 }
                )
            )
        );

        const user = userEvent.setup();
        render(<AgentDrawer projectId={PROJECT_ID} onClose={() => undefined} />, {
            route: `/projects/${PROJECT_ID}/robots`,
            path: '/projects/:project_id/robots',
        });

        const startButton = await screen.findByRole('button', { name: /start opencode session/i });
        await user.click(startButton);

        expect(await screen.findByLabelText(/agent prompt/i)).toBeInTheDocument();
    });

    it('shows a diagnostic message when the OpenCode binary is missing', async () => {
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
