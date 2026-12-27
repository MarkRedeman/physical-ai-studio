import { useState } from 'react';

import { clsx } from 'clsx';

import { ToolChatItem, ToolDiffContent } from './types';

import classes from './agent-tool-card.module.css';

interface DiffLine {
    kind: 'context' | 'added' | 'removed';
    text: string;
}

function splitLines(text: string): string[] {
    if (text === '') {
        return [];
    }
    const lines = text.split('\n');
    if (lines.at(-1) === '') {
        lines.pop();
    }
    return lines;
}

function computeLineDiff(oldText: string | null | undefined, newText: string): DiffLine[] {
    const oldLines = oldText ? splitLines(oldText) : [];
    const newLines = splitLines(newText);

    if (oldLines.length === 0) {
        return newLines.map((text) => ({ kind: 'added', text }));
    }

    // Standard LCS dynamic programming table for concise, dependency-free unified diffs.
    // Guard against huge files by falling back to simple removed/added blocks.
    const maxCells = 200_000;
    if (oldLines.length * newLines.length > maxCells) {
        return [
            ...oldLines.map((text): DiffLine => ({ kind: 'removed', text })),
            ...newLines.map((text): DiffLine => ({ kind: 'added', text })),
        ];
    }

    const m = oldLines.length;
    const n = newLines.length;
    const dp: number[][] = Array.from({ length: m + 1 }, () => Array<number>(n + 1).fill(0));

    for (let i = m - 1; i >= 0; i -= 1) {
        for (let j = n - 1; j >= 0; j -= 1) {
            dp[i][j] = oldLines[i] === newLines[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
        }
    }

    const result: DiffLine[] = [];
    let i = 0;
    let j = 0;
    while (i < m && j < n) {
        if (oldLines[i] === newLines[j]) {
            result.push({ kind: 'context', text: oldLines[i] });
            i += 1;
            j += 1;
        } else if (dp[i + 1][j] >= dp[i][j + 1]) {
            result.push({ kind: 'removed', text: oldLines[i] });
            i += 1;
        } else {
            result.push({ kind: 'added', text: newLines[j] });
            j += 1;
        }
    }
    while (i < m) {
        result.push({ kind: 'removed', text: oldLines[i] });
        i += 1;
    }
    while (j < n) {
        result.push({ kind: 'added', text: newLines[j] });
        j += 1;
    }
    return result;
}

function formatPayload(value: unknown): string {
    if (typeof value === 'string') {
        return value;
    }
    try {
        return JSON.stringify(value, null, 2);
    } catch {
        return String(value);
    }
}

const DiffBlock = ({ diff }: { diff: ToolDiffContent }) => {
    const lines = computeLineDiff(diff.old_text, diff.new_text);

    return (
        <div className={classes.diffContainer}>
            <div className={classes.diffHeader}>{diff.path}</div>
            <pre className={classes.diffLines}>
                {lines.map((line, index) => {
                    const prefix = line.kind === 'added' ? '+ ' : line.kind === 'removed' ? '- ' : '  ';
                    return (
                        <span
                            key={`${index}-${line.kind}`}
                            className={clsx(classes.diffLine, {
                                [classes.diffAdded]: line.kind === 'added',
                                [classes.diffRemoved]: line.kind === 'removed',
                                [classes.diffContext]: line.kind === 'context',
                            })}
                        >
                            {prefix}
                            {line.text}
                        </span>
                    );
                })}
            </pre>
        </div>
    );
};

export const AgentToolCard = ({ item }: { item: ToolChatItem }) => {
    const diffs = (item.content ?? []).filter((entry): entry is ToolDiffContent => entry.type === 'diff');
    const textBlocks = (item.content ?? []).filter((entry) => entry.type === 'text');
    const hasInput = item.rawInput !== undefined && item.rawInput !== null;
    const hasOutput = item.rawOutput !== undefined && item.rawOutput !== null;
    const hasDetails = diffs.length > 0 || textBlocks.length > 0 || hasInput || hasOutput;

    const [userExpanded, setUserExpanded] = useState<boolean | null>(null);
    const expanded = userExpanded ?? diffs.length > 0;

    const statusClass = clsx(classes.statusBadge, {
        [classes.statusCompleted]: item.status === 'completed',
        [classes.statusFailed]: item.status === 'failed',
        [classes.statusRunning]: item.status === 'in_progress' || item.status === 'pending',
    });

    return (
        <div className={classes.card}>
            <button
                type='button'
                className={classes.headerButton}
                aria-expanded={hasDetails ? expanded : undefined}
                disabled={!hasDetails}
                onClick={() => setUserExpanded(!expanded)}
            >
                <span className={classes.headerLeft}>
                    {hasDetails ? <span className={classes.chevron}>{expanded ? '▾' : '▸'}</span> : null}
                    <span className={classes.title}>{item.title}</span>
                    {item.name && item.name !== item.title ? (
                        <span className={classes.toolName}>{item.name}</span>
                    ) : null}
                </span>
                <span className={statusClass}>{item.status}</span>
            </button>

            {hasDetails && expanded ? (
                <div className={classes.body}>
                    {diffs.map((diff, idx) => (
                        <DiffBlock key={`${diff.path}-${idx}`} diff={diff} />
                    ))}

                    {hasInput ? (
                        <div>
                            <div className={classes.sectionLabel}>Input</div>
                            <pre className={classes.payloadPre}>{formatPayload(item.rawInput)}</pre>
                        </div>
                    ) : null}

                    {hasOutput ? (
                        <div>
                            <div className={classes.sectionLabel}>Output</div>
                            <pre className={classes.payloadPre}>{formatPayload(item.rawOutput)}</pre>
                        </div>
                    ) : null}

                    {textBlocks.map((block, idx) => (
                        <div key={`text-${idx}`}>
                            <div className={classes.sectionLabel}>Output</div>
                            <pre className={classes.payloadPre}>{block.text}</pre>
                        </div>
                    ))}
                </div>
            ) : null}
        </div>
    );
};
