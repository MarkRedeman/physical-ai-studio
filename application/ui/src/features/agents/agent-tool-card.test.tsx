import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { render } from '../../test-utils/render';
import { AgentToolCard } from './agent-tool-card';
import { ToolChatItem } from './types';

describe('AgentToolCard', () => {
    it('is collapsed by default for regular tool calls and expands to show input and output', async () => {
        const user = userEvent.setup();
        const item: ToolChatItem = {
            id: 'tool-1',
            kind: 'tool',
            toolCallId: 'tc-1',
            title: 'Discover serial ports',
            name: 'discover_serial_ports',
            status: 'completed',
            rawInput: { include_virtual: false },
            rawOutput: { ports: ['/dev/ttyACM0'] },
        };

        render(<AgentToolCard item={item} />);

        const header = screen.getByRole('button', { name: /discover serial ports/i });
        expect(header).toHaveAttribute('aria-expanded', 'false');
        expect(screen.queryByText(/\/dev\/ttyACM0/)).not.toBeInTheDocument();

        await user.click(header);

        expect(header).toHaveAttribute('aria-expanded', 'true');
        expect(screen.getByText(/"include_virtual": false/)).toBeInTheDocument();
        expect(screen.getByText(/"\/dev\/ttyACM0"/)).toBeInTheDocument();
    });

    it('auto-expands diff cards and shows added and removed lines', () => {
        const item: ToolChatItem = {
            id: 'tool-2',
            kind: 'tool',
            toolCallId: 'tc-2',
            title: 'Edit config.yaml',
            status: 'completed',
            content: [
                {
                    type: 'diff',
                    path: 'config.yaml',
                    old_text: 'port: /dev/ttyUSB0\nbaud: 1000000\n',
                    new_text: 'port: /dev/ttyACM0\nbaud: 1000000\n',
                },
            ],
        };

        render(<AgentToolCard item={item} />);

        expect(screen.getByRole('button', { name: /edit config\.yaml/i })).toHaveAttribute('aria-expanded', 'true');
        expect(screen.getByText('config.yaml')).toBeInTheDocument();
        expect(screen.getByText('- port: /dev/ttyUSB0')).toBeInTheDocument();
        expect(screen.getByText('+ port: /dev/ttyACM0')).toBeInTheDocument();
    });
});
