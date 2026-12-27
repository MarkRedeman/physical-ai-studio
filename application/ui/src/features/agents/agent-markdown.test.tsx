import { rs } from '@rstest/core';
import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { render } from '../../test-utils/render';
import { AgentMarkdown } from './agent-markdown';

describe('AgentMarkdown', () => {
    it('renders GFM tables, lists, inline code, and safe external links', () => {
        const markdown = [
            '## Diagnostics',
            '',
            '- Port: `/dev/ttyACM0`',
            '- Docs: [ACP](https://agentclientprotocol.com)',
            '',
            '| Device | Status |',
            '| --- | --- |',
            '| SO-101 | online |',
        ].join('\n');

        render(<AgentMarkdown content={markdown} />);

        expect(screen.getByRole('heading', { name: 'Diagnostics' })).toBeInTheDocument();
        expect(screen.getByText('/dev/ttyACM0').tagName).toBe('CODE');
        expect(screen.getByRole('table')).toBeInTheDocument();
        expect(screen.getByText('SO-101')).toBeInTheDocument();

        const link = screen.getByRole('link', { name: 'ACP' });
        expect(link).toHaveAttribute('target', '_blank');
        expect(link).toHaveAttribute('rel', 'noopener noreferrer');
    });

    it('renders fenced code blocks with language header and copy button', async () => {
        const user = userEvent.setup();
        const writeText = rs.spyOn(navigator.clipboard, 'writeText').mockResolvedValue(undefined);

        render(<AgentMarkdown content={'```bash\nls /dev/ttyACM*\n```'} />);

        expect(screen.getByText('bash')).toBeInTheDocument();
        expect(screen.getByText('ls /dev/ttyACM*')).toBeInTheDocument();

        await user.click(screen.getByRole('button', { name: /copy/i }));
        expect(writeText).toHaveBeenCalledWith('ls /dev/ttyACM*');
        expect(await screen.findByRole('button', { name: /copied/i })).toBeInTheDocument();
    });

    it('does not render raw HTML script tags', () => {
        const { container } = render(<AgentMarkdown content={'Hello <script>window.__xss=1</script> world'} />);

        expect(container.querySelector('script')).toBeNull();
        expect(screen.getByText(/Hello/i)).toBeInTheDocument();
    });
});
