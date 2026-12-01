import { rs } from '@rstest/core';
import { fireEvent, screen } from '@testing-library/react';

import { render } from '../../../test-utils/render';
import { InferenceMode, InferenceProvider, InferenceToolbar } from './inference-mode';

const send = rs.fn();
send.mockResolvedValue({ ok: true });

rs.mock('../runtime-session-provider', () => ({
    ERROR_TOAST: {},
    failureOf: () => null,
    useRuntimeSession: () => ({
        state: {
            environment: { name: 'Bench', cameras: [] },
            model: { model_id: 'm', name: 'ACT', backend: 'torch', device: 'cpu', tasks: ['pick', 'place'] },
        },
        statuses: {},
        send,
        isLoading: false,
    }),
}));
rs.mock('./part-controls', () => ({ usePartControls: () => ({ pendingPart: null }) }));
rs.mock('./session-mode', () => ({
    useSessionMode: () => ({ mode: 'inference', run: (command: unknown) => send(command), isPending: false }),
}));

const renderInference = () =>
    render(
        <InferenceProvider>
            <InferenceMode />
            <InferenceToolbar backButton={null} />
        </InferenceProvider>,
        { route: '/projects/project-1/inference', path: '/projects/:project_id/inference' }
    );

describe('InferenceMode', () => {
    it('runs a multi-task model on one of its tasks, without free text', async () => {
        renderInference();

        expect(screen.queryByRole('textbox', { name: 'Task' })).not.toBeInTheDocument();
        fireEvent.click(await screen.findByRole('button', { name: 'Run model' }));

        expect(send).toHaveBeenCalledWith(
            expect.objectContaining({
                command: 'set_control',
                control: expect.objectContaining({ type: 'model', task: 'pick' }),
            })
        );
    });
});
