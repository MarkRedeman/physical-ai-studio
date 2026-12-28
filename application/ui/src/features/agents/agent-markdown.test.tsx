import { rs } from '@rstest/core';
import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { render } from '../../test-utils/render';
import { AgentMarkdown, extractSuggestions } from './agent-markdown';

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

    it('extracts clickable suggestions from fenced suggestions blocks and hides partial fences', () => {
        const full = [
            'Camera `/dev/video0` is busy.',
            '',
            '### Next steps',
            '1. Stop the active recording session.',
            '',
            '```suggestions',
            'Check live runtime sessions',
            'Run USB doctor',
            '```',
        ].join('\n');

        const parsed = extractSuggestions(full);
        expect(parsed.body).toContain('Camera `/dev/video0` is busy.');
        expect(parsed.body).not.toContain('```suggestions');
        expect(parsed.suggestions).toEqual(['Check live runtime sessions', 'Run USB doctor']);

        const partial = 'Summary text.\n\n```suggestions\nCheck live';
        const partialParsed = extractSuggestions(partial);
        expect(partialParsed.body).toBe('Summary text.');
        expect(partialParsed.suggestions).toEqual([]);
    });

    it('renders studio-card fenced blocks as interactive Studio entity cards', () => {
        const md = [
            'Found your robot:',
            '',
            '```studio-card',
            '{"type": "robot", "id": "r-1", "name": "SO-101", "robot_type": "SO101_Follower", "status": "online"}',
            '```',
        ].join('\n');

        render(<AgentMarkdown content={md} />, {
            route: '/projects/p-1/robots',
            path: '/projects/:project_id/robots',
        });

        expect(screen.getByTestId('studio-card-robot')).toBeInTheDocument();
        expect(screen.getByText('SO-101')).toBeInTheDocument();
        expect(screen.getByRole('link', { name: 'Show' })).toHaveAttribute('href', '/projects/p-1/robots/r-1');
    });

    it('renders valid relative in-app paths as React Router links and strips hallucinated routes', () => {
        render(
            <AgentMarkdown
                content={
                    'Go to [Add a robot](/projects/p-1/robots/new), ' +
                    '[Fake page](/settings/video-encoding), ' +
                    '[Template](/projects/<id>/robots), or [Docs](https://docs.openvino.ai).'
                }
            />
        );

        const internalLink = screen.getByRole('link', { name: 'Add a robot' });
        expect(internalLink).toHaveAttribute('href', '/projects/p-1/robots/new');
        expect(internalLink).not.toHaveAttribute('target');

        // Hallucinated or placeholder routes render as plain text instead of broken links
        expect(screen.queryByRole('link', { name: 'Fake page' })).not.toBeInTheDocument();
        expect(screen.getByText('Fake page')).toBeInTheDocument();
        expect(screen.queryByRole('link', { name: 'Template' })).not.toBeInTheDocument();
        expect(screen.getByText('Template')).toBeInTheDocument();

        const externalLink = screen.getByRole('link', { name: 'Docs' });
        expect(externalLink).toHaveAttribute('target', '_blank');
        expect(externalLink).toHaveAttribute('rel', 'noopener noreferrer');
    });
});
