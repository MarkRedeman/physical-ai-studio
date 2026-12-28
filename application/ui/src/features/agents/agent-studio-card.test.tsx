import { screen } from '@testing-library/react';

import { render } from '../../test-utils/render';
import { AgentStudioCardBlock } from './agent-studio-card';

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
});
