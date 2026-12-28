import { ComponentPropsWithoutRef, ReactNode, useState } from 'react';

import Markdown, { Components } from 'react-markdown';
import { Link, matchPath } from 'react-router';
import remarkGfm from 'remark-gfm';

import { paths } from '../../paths';
import { AgentStudioCardBlock } from './agent-studio-card';

import classes from './agent-markdown.module.css';

const APP_ROUTE_PATTERNS: readonly string[] = [
    paths.projects.index.pattern,
    paths.settings.index.pattern,
    paths.settings.trainingTargets.pattern,
    paths.settings.hotkeys.pattern,
    paths.plugins.index.pattern,
    paths.project.index.pattern,
    paths.project.robots.index.pattern,
    paths.project.robots.new.pattern,
    paths.project.robots.so101Setup.pattern,
    paths.project.robots.rebotRsSetup.pattern,
    paths.project.robots.stararmSetup.pattern,
    paths.project.robots.zeroCalibration.pattern,
    paths.project.robots.show.pattern,
    paths.project.robots.edit.pattern,
    paths.project.cameras.index.pattern,
    paths.project.cameras.new.pattern,
    paths.project.cameras.show.pattern,
    paths.project.cameras.edit.pattern,
    paths.project.environments.index.pattern,
    paths.project.environments.new.pattern,
    paths.project.environments.show.pattern,
    paths.project.environments.edit.pattern,
    paths.project.environments.datasets.pattern,
    paths.project.environments.models.pattern,
    paths.project.datasets.index.pattern,
    paths.project.datasets.show.pattern,
    paths.project.datasets.showEpisode.pattern,
    paths.project.datasets.record.pattern,
    paths.project.models.index.pattern,
    paths.project.models.inference.pattern,
];

const PLACEHOLDER_SEGMENT_RE = /[<>:{}]/;

export function resolveValidAppRoute(href: string): string | null {
    const trimmed = href.trim();
    let candidate = trimmed;

    if (trimmed.startsWith('http://') || trimmed.startsWith('https://')) {
        try {
            const parsed = new URL(trimmed);
            if (typeof window === 'undefined' || parsed.origin !== window.location.origin) {
                return null;
            }
            candidate = `${parsed.pathname}${parsed.search}${parsed.hash}`;
        } catch {
            return null;
        }
    }

    if (!candidate.startsWith('/') || candidate.startsWith('//')) {
        return null;
    }

    const rawPathname = candidate.split(/[?#]/, 1)[0];
    let decodedPathname = rawPathname;
    try {
        decodedPathname = decodeURIComponent(rawPathname);
    } catch {
        return null;
    }
    if (PLACEHOLDER_SEGMENT_RE.test(decodedPathname)) {
        return null;
    }

    const matched = APP_ROUTE_PATTERNS.some((pattern) => matchPath({ path: pattern, end: true }, rawPathname) !== null);
    return matched ? candidate : null;
}

function isInternalCandidate(href: string): boolean {
    const trimmed = href.trim();
    if (trimmed.startsWith('/') && !trimmed.startsWith('//')) {
        return true;
    }
    if (trimmed.startsWith('http://') || trimmed.startsWith('https://')) {
        try {
            const parsed = new URL(trimmed);
            return typeof window !== 'undefined' && parsed.origin === window.location.origin;
        } catch {
            return false;
        }
    }
    return false;
}

interface AgentMarkdownProps {
    content: string;
}

const SUGGESTIONS_BLOCK_RE = /```suggestions\s*\n([\s\S]*?)```/g;
const TRAILING_PARTIAL_SUGGESTIONS_RE = /\n?```suggestions[\s\S]*$/;

export function extractSuggestions(content: string): { body: string; suggestions: string[] } {
    const suggestions: string[] = [];
    let body = content.replace(SUGGESTIONS_BLOCK_RE, (_match, block: string) => {
        for (const rawLine of block.split('\n')) {
            const cleaned = rawLine.replace(/^[-*•\d.)\s]+/, '').trim();
            if (cleaned) {
                suggestions.push(cleaned);
            }
        }
        return '';
    });
    // Hide an in-progress trailing ```suggestions fence while streaming.
    body = body.replace(TRAILING_PARTIAL_SUGGESTIONS_RE, '').trim();
    return { body, suggestions };
}

const CodeBlock = ({ language, code }: { language: string; code: string }) => {
    const [copied, setCopied] = useState(false);

    const handleCopy = () => {
        void navigator.clipboard?.writeText(code).then(() => {
            setCopied(true);
            setTimeout(() => setCopied(false), 1500);
        });
    };

    return (
        <div className={classes.codeBlock}>
            <div className={classes.codeHeader}>
                <span>{language || 'text'}</span>
                <button type='button' className={classes.copyButton} onClick={handleCopy}>
                    {copied ? 'Copied' : 'Copy'}
                </button>
            </div>
            <pre className={classes.pre}>
                <code>{code}</code>
            </pre>
        </div>
    );
};

function extractText(children: ReactNode): string {
    if (typeof children === 'string') {
        return children;
    }
    if (Array.isArray(children)) {
        return children.map(extractText).join('');
    }
    return '';
}

const markdownComponents: Components = {
    a({ href, children, ...props }: ComponentPropsWithoutRef<'a'>) {
        if (!href) {
            return <span>{children}</span>;
        }

        if (isInternalCandidate(href)) {
            const validAppRoute = resolveValidAppRoute(href);
            if (validAppRoute) {
                return <Link to={validAppRoute}>{children}</Link>;
            }
            return <span>{children}</span>;
        }

        if (href.startsWith('https://') || href.startsWith('http://')) {
            return (
                <a href={href} target='_blank' rel='noopener noreferrer' {...props}>
                    {children}
                </a>
            );
        }

        return <span>{children}</span>;
    },
    pre({ children }: ComponentPropsWithoutRef<'pre'>) {
        return <>{children}</>;
    },
    code({ className, children, ...props }: ComponentPropsWithoutRef<'code'>) {
        const match = /language-([\w-]+)/.exec(className ?? '');
        const rawText = extractText(children);
        const language = match?.[1] ?? '';

        if (language === 'studio-card') {
            return <AgentStudioCardBlock raw={rawText.trim()} />;
        }

        const isBlock = Boolean(match) || rawText.includes('\n');

        if (isBlock) {
            return <CodeBlock language={language} code={rawText.replace(/\n$/, '')} />;
        }

        return (
            <code className={classes.inlineCode} {...props}>
                {children}
            </code>
        );
    },
    table({ children, ...props }: ComponentPropsWithoutRef<'table'>) {
        return (
            <div className={classes.tableWrapper}>
                <table className={classes.table} {...props}>
                    {children}
                </table>
            </div>
        );
    },
};

export const AgentMarkdown = ({ content }: AgentMarkdownProps) => {
    return (
        <div className={classes.markdown}>
            <Markdown remarkPlugins={[remarkGfm]} components={markdownComponents}>
                {content}
            </Markdown>
        </div>
    );
};
