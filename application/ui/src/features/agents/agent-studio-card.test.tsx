import { rs } from '@rstest/core';
import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { http } from '../../api/utils';
import { server } from '../../msw-node-setup';
import { render } from '../../test-utils/render';
import { AgentStudioCardBlock } from './agent-studio-card';

rs.mock('../cameras/websocket-camera', () => ({
    WebsocketCamera: ({ camera }: { camera: { name: string } }) => (
        <div data-testid='mock-live-camera'>Live stream: {camera.name}</div>
    ),
}));

const PROJECT_ID = 'proj-42';

describe('AgentStudioCardBlock', () => {
    it('renders a robot card with status, metadata chips, and deep links', () => {
        const raw = JSON.stringify({
            type: 'robot',
            id: 'robot-1',
            name: 'SO-101 Follower',
            robot_type: 'SO101_Follower',
            status: 'offline',
            port: '/dev/ttyACM0',
        });

        render(<AgentStudioCardBlock raw={raw} />, {
            route: `/projects/${PROJECT_ID}/robots`,
            path: '/projects/:project_id/robots',
        });

        expect(screen.getByTestId('studio-card-robot')).toBeInTheDocument();
        expect(screen.getByText('SO-101 Follower')).toBeInTheDocument();
        expect(screen.getByText('SO101_Follower')).toBeInTheDocument();
        expect(screen.getByText('offline')).toBeInTheDocument();
        expect(screen.getByText('port: /dev/ttyACM0')).toBeInTheDocument();

        const showLink = screen.getByRole('link', { name: 'Show' });
        expect(showLink).toHaveAttribute('href', `/projects/${PROJECT_ID}/robots/robot-1`);
        const editLink = screen.getByRole('link', { name: 'Edit' });
        expect(editLink).toHaveAttribute('href', `/projects/${PROJECT_ID}/robots/robot-1/edit`);
    });

    it('renders Show and Edit buttons outside a project when project_id is provided on the card', () => {
        const raw = JSON.stringify({
            type: 'environment',
            id: 'env-1',
            project_id: 'proj-99',
            name: 'SO101 Teleop',
        });

        render(<AgentStudioCardBlock raw={raw} />, {
            route: '/projects',
            path: '/projects',
        });

        expect(screen.getByRole('link', { name: 'Show' })).toHaveAttribute(
            'href',
            '/projects/proj-99/environments/env-1'
        );
        expect(screen.getByRole('link', { name: 'Edit' })).toHaveAttribute(
            'href',
            '/projects/proj-99/environments/env-1/edit'
        );
    });

    it('renders a stack of multiple domain cards (camera, dataset, model, project)', () => {
        const raw = JSON.stringify([
            {
                type: 'camera',
                id: 'cam-1',
                name: 'Wrist Cam',
                driver: 'usb_camera',
                status: 'available',
                details: { resolution: '640x480' },
            },
            {
                type: 'dataset',
                id: 'ds-1',
                name: 'Pick and Place',
                episodes: 50,
                fps: 30,
            },
            {
                type: 'model',
                id: 'm-1',
                name: 'ACT Policy v1',
                policy: 'act',
                loss: 0.14,
            },
            {
                type: 'project',
                id: 'proj-99',
                name: 'New Cell',
            },
        ]);

        render(<AgentStudioCardBlock raw={raw} />, {
            route: `/projects/${PROJECT_ID}/robots`,
            path: '/projects/:project_id/robots',
        });

        expect(screen.getByTestId('studio-card-camera')).toBeInTheDocument();
        expect(screen.getByText('resolution: 640x480')).toBeInTheDocument();
        expect(screen.getByTestId('studio-card-dataset')).toBeInTheDocument();
        expect(screen.getByText('episodes: 50')).toBeInTheDocument();
        expect(screen.getByTestId('studio-card-model')).toBeInTheDocument();
        expect(screen.getByRole('link', { name: 'View models' })).toHaveAttribute(
            'href',
            `/projects/${PROJECT_ID}/models`
        );
        expect(screen.getByTestId('studio-card-project')).toBeInTheDocument();
        expect(screen.getByRole('link', { name: 'Open project' })).toHaveAttribute('href', '/projects/proj-99');
    });

    it('shows a loading placeholder when JSON is still streaming', () => {
        render(<AgentStudioCardBlock raw='{"type": "robot", "name": "SO-' />);

        expect(screen.getByText('Loading card…')).toBeInTheDocument();
    });

    it('toggles a live camera preview for both configured and discovered camera cards', async () => {
        server.use(
            http.get('/api/projects/{project_id}/cameras/{camera_id}', () =>
                HttpResponse.json({
                    id: 'cam-1',
                    name: 'Overview Camera',
                    driver: 'usb_camera',
                    hardware_name: 'Innomaker U20CAM',
                    fingerprint: { index: 32, bus: 'usb-2.1.1' },
                    payload: { width: 640, height: 480, fps: 30 },
                })
            )
        );

        const user = userEvent.setup();
        render(
            <AgentStudioCardBlock
                raw={JSON.stringify([
                    {
                        type: 'camera',
                        id: 'cam-1',
                        project_id: PROJECT_ID,
                        name: 'Overview Camera',
                        driver: 'usb_camera',
                    },
                    {
                        type: 'camera',
                        name: 'Discovered Cam',
                        driver: 'usb_camera',
                        fingerprint: { index: 34, bus: 'usb-2.1.4' },
                    },
                ])}
            />,
            {
                route: `/projects/${PROJECT_ID}/cameras`,
                path: '/projects/:project_id/cameras',
            }
        );

        const previewButtons = screen.getAllByRole('button', { name: 'Preview' });
        expect(previewButtons).toHaveLength(2);

        await user.click(previewButtons[0]);
        expect(await screen.findByText('Live stream: Overview Camera')).toBeInTheDocument();

        await user.click(screen.getByRole('button', { name: 'Stop preview' }));
        expect(screen.queryByText('Live stream: Overview Camera')).not.toBeInTheDocument();

        await user.click(screen.getAllByRole('button', { name: 'Preview' })[1]);
        expect(await screen.findByText('Live stream: Discovered Cam')).toBeInTheDocument();
    });

    it('fetches and renders a local Markdown documentation file inside StudioCardDocumentation', async () => {
        server.use(
            http.get('/api/agents/docs', () =>
                HttpResponse.json({
                    path: 'how-to/environments.md',
                    title: 'Environment Setup',
                    content: '# Environment Setup\n\nWire your **leader** and **follower** arms together.',
                    url: 'https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/docs/how-to/environments.md',
                })
            )
        );

        const user = userEvent.setup();
        render(
            <AgentStudioCardBlock
                raw={JSON.stringify({
                    type: 'documentation',
                    path: 'how-to/environments.md',
                    title: 'Configure Robots, Cameras, and Environments',
                })}
            />
        );

        expect(screen.getByTestId('studio-card-documentation')).toBeInTheDocument();
        expect(await screen.findByText(/Wire your/i)).toBeInTheDocument();
        expect(screen.getByRole('link', { name: 'Open on GitHub' })).toHaveAttribute(
            'href',
            'https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/docs/how-to/environments.md'
        );

        await user.click(screen.getByRole('button', { name: 'Collapse' }));
        expect(screen.queryByText(/Wire your/i)).not.toBeInTheDocument();
    });
});
