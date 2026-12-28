import { KeyboardEvent, useEffect, useRef, useState } from 'react';

import {
    ActionButton,
    Button,
    Flex,
    Heading,
    Item,
    Loading,
    Menu,
    MenuTrigger,
    ProgressCircle,
    Text,
} from '@geti-ui/ui';
import { MoreMenu, Play } from '@geti-ui/ui/icons';
import { useLocation } from 'react-router';

import { useAgentDrawer } from './agent-drawer-context';
import { AgentIntegrationsPanel } from './agent-integrations-panel';
import { AgentMarkdown, extractSuggestions } from './agent-markdown';
import { AgentToolCard } from './agent-tool-card';
import { AgentChatItem } from './types';
import { useAgentSession } from './use-agent-session';

import classes from './agent-drawer.module.css';

interface AgentDrawerProps {
    projectId?: string;
    onClose: () => void;
}

function getStarterPrompts(projectId: string | undefined, pathname: string): string[] {
    if (!projectId) {
        return [
            'Help me set up a new project for my robot and cameras',
            'Diagnose USB and camera connectivity on this machine',
            'Check my available GPU/NPU/OpenVINO hardware',
        ];
    }
    if (pathname.includes('/datasets')) {
        return [
            'Analyze my datasets for stalls, NaNs, or episode anomalies',
            'Summarize all datasets and tasks in this project',
            'Diagnose a connectivity problem with my robots or cameras',
        ];
    }
    if (pathname.includes('/models')) {
        return [
            "Analyze my latest model's training metrics and suggest improvements",
            'List available policy families and my local training hardware',
            'Inspect recent failed jobs and logs in this project',
        ];
    }
    return [
        'How do I add a robot and camera to this project?',
        'Diagnose a connectivity problem with my robots or cameras',
        'Run USB doctor and check for bandwidth or permission issues',
    ];
}

const ChatItemView = ({
    item,
    isLatest,
    canInteract,
    onSelectSuggestion,
    onRespondPermission,
}: {
    item: AgentChatItem;
    isLatest: boolean;
    canInteract: boolean;
    onSelectSuggestion: (prompt: string) => void;
    onRespondPermission: (requestId: string, optionId: string | null) => void;
}) => {
    if (item.kind === 'user') {
        return <div className={classes.userBubble}>{item.text}</div>;
    }

    if (item.kind === 'assistant') {
        const { body, suggestions } = extractSuggestions(item.text);
        return (
            <div className={classes.assistantGroup}>
                <div className={classes.assistantBubble}>
                    {item.thought ? (
                        <details className={classes.thoughtDetails}>
                            <summary>Reasoning</summary>
                            <AgentMarkdown content={item.thought} />
                        </details>
                    ) : null}
                    {body ? <AgentMarkdown content={body} /> : <div>...</div>}
                </div>
                {isLatest && suggestions.length > 0 ? (
                    <div className={classes.suggestionActions} aria-label='Suggested next actions'>
                        {suggestions.map((suggestion) => (
                            <button
                                key={suggestion}
                                type='button'
                                className={classes.suggestionButton}
                                disabled={!canInteract}
                                onClick={() => onSelectSuggestion(suggestion)}
                            >
                                {suggestion}
                            </button>
                        ))}
                    </div>
                ) : null}
            </div>
        );
    }

    if (item.kind === 'tool') {
        return <AgentToolCard item={item} />;
    }

    if (item.kind === 'permission') {
        const formattedInput =
            item.rawInput !== undefined && item.rawInput !== null
                ? typeof item.rawInput === 'string'
                    ? item.rawInput
                    : JSON.stringify(item.rawInput, null, 2)
                : null;
        return (
            <div className={classes.permissionCard}>
                <Text>
                    <strong>Approval required:</strong> {item.title}
                </Text>
                {formattedInput ? <pre className={classes.permissionPayload}>{formattedInput}</pre> : null}
                {item.resolved ? (
                    <Text>{item.resolvedOptionId ? `Selected: ${item.resolvedOptionId}` : 'Denied'}</Text>
                ) : (
                    <Flex gap='size-100' wrap>
                        {item.options.map((opt) => (
                            <Button
                                key={opt.option_id}
                                variant={opt.kind.startsWith('allow') ? 'accent' : 'secondary'}
                                onPress={() => onRespondPermission(item.requestId, opt.option_id)}
                            >
                                {opt.name}
                            </Button>
                        ))}
                        <Button variant='negative' onPress={() => onRespondPermission(item.requestId, null)}>
                            Deny
                        </Button>
                    </Flex>
                )}
            </div>
        );
    }

    return <div className={classes.errorCard}>{item.message}</div>;
};

export const AgentDrawer = ({ projectId, onClose }: AgentDrawerProps) => {
    const { pathname } = useLocation();
    const { pendingPrompt, clearPendingPrompt } = useAgentDrawer();
    const [draft, setDraft] = useState('');
    const [isManagingAgents, setIsManagingAgents] = useState(false);
    const messagesEndRef = useRef<HTMLDivElement | null>(null);

    const {
        agents,
        enabledAgents,
        isLoadingAgents,
        previousSessions,
        selectedAgentId,
        setSelectedAgentId,
        sessionId,
        agentName,
        configOptions,
        items,
        isBusy,
        startingTarget,
        deletingSessionId,
        isConnected,
        startSession,
        deletePreviousSession,
        closeSession,
        sendPrompt,
        cancelTurn,
        respondPermission,
        setConfigOption,
    } = useAgentSession(projectId, pathname);

    const activeAgent = enabledAgents.find((a) => a.id === selectedAgentId) ?? enabledAgents[0];
    const showManagePanel = !sessionId && (isManagingAgents || enabledAgents.length === 0);

    useEffect(() => {
        messagesEndRef.current?.scrollIntoView?.({ behavior: 'smooth' });
    }, [items]);

    useEffect(() => {
        if (pendingPrompt && sessionId && isConnected && !isBusy) {
            sendPrompt(pendingPrompt, { page: pathname, project_id: projectId });
            clearPendingPrompt();
        }
    }, [clearPendingPrompt, isBusy, isConnected, pathname, pendingPrompt, projectId, sendPrompt, sessionId]);

    const starterPrompts = getStarterPrompts(projectId, pathname);

    const handleSend = () => {
        if (!draft.trim()) {
            return;
        }
        sendPrompt(draft, { page: pathname, project_id: projectId });
        setDraft('');
    };

    const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
        if (event.key === 'Enter' && !event.shiftKey) {
            event.preventDefault();
            handleSend();
        }
    };

    return (
        <aside className={classes.drawer} aria-label='Agent assistant'>
            <div className={classes.header}>
                <Flex direction='column'>
                    <Heading level={4} margin={0}>
                        Agent{sessionId ? ` (${agentName})` : activeAgent ? ` (${activeAgent.name})` : ''}
                    </Heading>
                    <span className={classes.contextTag}>
                        {sessionId ? (isConnected ? 'Connected via ACP' : 'Connecting…') : 'Not started'}
                    </span>
                </Flex>
                <Flex gap='size-100' alignItems='center'>
                    {sessionId ? (
                        <Button variant='secondary' onPress={() => void closeSession()}>
                            End
                        </Button>
                    ) : enabledAgents.length > 0 ? (
                        <Button variant='secondary' onPress={() => setIsManagingAgents((open) => !open)}>
                            {isManagingAgents ? 'Back' : 'Manage'}
                        </Button>
                    ) : null}
                    <Button variant='secondary' onPress={onClose}>
                        Close
                    </Button>
                </Flex>
            </div>

            <div className={classes.messages}>
                {isLoadingAgents ? (
                    <Loading mode='inline' />
                ) : showManagePanel ? (
                    <AgentIntegrationsPanel
                        agents={agents}
                        showDoneButton={enabledAgents.length > 0}
                        onDone={() => setIsManagingAgents(false)}
                    />
                ) : !sessionId ? (
                    <Flex direction='column' gap='size-150'>
                        {pendingPrompt ? (
                            <div className={classes.pendingPromptBanner}>
                                <strong>Ready to ask:</strong> {pendingPrompt}
                            </div>
                        ) : null}
                        <Text>
                            Connect your local ACP agent to inspect {projectId ? 'this project' : 'your machine'}, debug
                            robot or camera connections, and configure projects or environments.
                        </Text>
                        {enabledAgents.length > 0 ? (
                            <label className={classes.agentPickerField}>
                                <span className={classes.configLabel}>Agent</span>
                                <select
                                    aria-label='Agent'
                                    className={classes.agentPickerSelect}
                                    value={activeAgent?.id ?? selectedAgentId}
                                    disabled={startingTarget !== null}
                                    onChange={(e) => setSelectedAgentId(e.target.value)}
                                >
                                    {enabledAgents.map((agent) => {
                                        const suffix = agent.status === 'disabled' ? 'disabled' : 'unavailable';
                                        const label =
                                            agent.status === 'available' ? agent.name : `${agent.name} (${suffix})`;
                                        return (
                                            <option key={agent.id} value={agent.id}>
                                                {label}
                                            </option>
                                        );
                                    })}
                                </select>
                                {activeAgent ? (
                                    <span className={classes.contextTag}>{activeAgent.description}</span>
                                ) : null}
                            </label>
                        ) : null}
                        {activeAgent?.status === 'available' ? (
                            <>
                                <Button
                                    variant='accent'
                                    isPending={startingTarget === 'new'}
                                    isDisabled={startingTarget !== null && startingTarget !== 'new'}
                                    onPress={() => void startSession(activeAgent.id)}
                                >
                                    Start {activeAgent.name} session
                                </Button>

                                {previousSessions.length > 0 ? (
                                    <div className={classes.previousSessions}>
                                        <Heading level={5} margin={0}>
                                            Previous sessions
                                        </Heading>
                                        {previousSessions.map((prev) => {
                                            const label = prev.title || prev.session_id;
                                            const isResumingThis = startingTarget === prev.session_id;
                                            const isDeletingThis = deletingSessionId === prev.session_id;
                                            const isRowDisabled =
                                                (startingTarget !== null && !isResumingThis) || isDeletingThis;

                                            return (
                                                <div key={prev.session_id} className={classes.previousSessionRow}>
                                                    <div className={classes.previousSessionMeta}>
                                                        <span className={classes.previousSessionTitle}>{label}</span>
                                                        {prev.updated_at ? (
                                                            <span className={classes.previousSessionDate}>
                                                                {new Date(prev.updated_at).toLocaleString()}
                                                            </span>
                                                        ) : null}
                                                    </div>
                                                    <Flex alignItems='center' gap='size-50'>
                                                        <ActionButton
                                                            isQuiet
                                                            aria-label={`Resume ${label}`}
                                                            isDisabled={isRowDisabled || isResumingThis}
                                                            onPress={() =>
                                                                void startSession(activeAgent.id, prev.session_id)
                                                            }
                                                        >
                                                            {isResumingThis ? (
                                                                <ProgressCircle
                                                                    size='S'
                                                                    isIndeterminate
                                                                    aria-label={`Resuming ${label}`}
                                                                />
                                                            ) : (
                                                                <Play />
                                                            )}
                                                        </ActionButton>
                                                        <MenuTrigger>
                                                            <ActionButton
                                                                isQuiet
                                                                aria-label={`Session options for ${label}`}
                                                                isDisabled={startingTarget !== null || isDeletingThis}
                                                            >
                                                                <MoreMenu />
                                                            </ActionButton>
                                                            <Menu
                                                                onAction={(key) => {
                                                                    if (key === 'delete') {
                                                                        void deletePreviousSession(
                                                                            prev.session_id,
                                                                            activeAgent.id
                                                                        );
                                                                    }
                                                                }}
                                                            >
                                                                <Item key='delete'>Delete</Item>
                                                            </Menu>
                                                        </MenuTrigger>
                                                    </Flex>
                                                </div>
                                            );
                                        })}
                                    </div>
                                ) : null}
                            </>
                        ) : (
                            <div className={classes.errorCard}>
                                {activeAgent?.status_detail ??
                                    'No local ACP agent was found. Install OpenCode so `opencode acp` is on PATH.'}
                            </div>
                        )}
                    </Flex>
                ) : items.length === 0 ? (
                    <Flex direction='column' gap='size-125'>
                        <Text>Session ready. Pick a starter prompt or ask anything below:</Text>
                        <div className={classes.starterPrompts}>
                            {starterPrompts.map((promptText) => (
                                <button
                                    key={promptText}
                                    type='button'
                                    className={classes.starterPromptChip}
                                    disabled={!isConnected || isBusy}
                                    onClick={() => sendPrompt(promptText, { page: pathname })}
                                >
                                    {promptText}
                                </button>
                            ))}
                        </div>
                    </Flex>
                ) : (
                    <>
                        {items.map((item, idx) => (
                            <ChatItemView
                                key={item.id}
                                item={item}
                                isLatest={idx === items.length - 1}
                                canInteract={isConnected && !isBusy}
                                onSelectSuggestion={(promptText) => sendPrompt(promptText, { page: pathname })}
                                onRespondPermission={respondPermission}
                            />
                        ))}
                        {isBusy ? (
                            <div className={classes.busyIndicator} role='status' aria-live='polite'>
                                <ProgressCircle size='S' isIndeterminate aria-label='Agent working' />
                                <span>
                                    {(() => {
                                        const runningTool = [...items]
                                            .reverse()
                                            .find((i) => i.kind === 'tool' && i.status === 'in_progress');
                                        return runningTool && runningTool.kind === 'tool'
                                            ? `Running ${runningTool.title}…`
                                            : 'Thinking…';
                                    })()}
                                </span>
                            </div>
                        ) : null}
                    </>
                )}
                <div ref={messagesEndRef} />
            </div>

            {sessionId ? (
                <div className={classes.composer}>
                    <span className={classes.contextTag}>Page context: {pathname}</span>
                    <textarea
                        className={classes.textarea}
                        aria-label='Agent prompt'
                        placeholder='Ask OpenCode to inspect hardware, debug connections, or configure your project…'
                        value={draft}
                        onChange={(e) => setDraft(e.target.value)}
                        onKeyDown={handleKeyDown}
                        disabled={!isConnected || isBusy}
                    />
                    {configOptions.length > 0 ? (
                        <div className={classes.configBar}>
                            {configOptions.map((opt) => (
                                <label key={opt.id} className={classes.configField}>
                                    <span className={classes.configLabel}>{opt.name}</span>
                                    <select
                                        aria-label={opt.name}
                                        className={classes.configSelect}
                                        value={opt.current_value}
                                        disabled={!isConnected || isBusy}
                                        onChange={(e) => setConfigOption(opt.id, e.target.value)}
                                    >
                                        {opt.options.map((choice) => (
                                            <option key={choice.value} value={choice.value}>
                                                {choice.name}
                                            </option>
                                        ))}
                                    </select>
                                </label>
                            ))}
                        </div>
                    ) : null}
                    <Flex justifyContent='end' gap='size-100'>
                        {isBusy ? (
                            <Button variant='negative' onPress={cancelTurn}>
                                Stop
                            </Button>
                        ) : (
                            <Button variant='accent' isDisabled={!isConnected || !draft.trim()} onPress={handleSend}>
                                Send
                            </Button>
                        )}
                    </Flex>
                </div>
            ) : null}
        </aside>
    );
};
