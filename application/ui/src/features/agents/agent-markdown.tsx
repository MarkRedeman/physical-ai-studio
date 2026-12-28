import { ComponentPropsWithoutRef, ReactNode, useState } from 'react';

import Markdown, { Components } from 'react-markdown';
import { Link } from 'react-router';
import remarkGfm from 'remark-gfm';

import { AgentStudioCardBlock } from './agent-studio-card';

import classes from './agent-markdown.module.css';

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
        if (href && href.startsWith('/') && !href.startsWith('//')) {
            return <Link to={href}>{children}</Link>;
        }
        return (
            <a href={href} target='_blank' rel='noopener noreferrer' {...props}>
                {children}
            </a>
        );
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
