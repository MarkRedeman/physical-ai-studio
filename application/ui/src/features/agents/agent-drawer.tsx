import { KeyboardEvent, useEffect, useRef, useState } from 'react';

import { Button, Flex, Heading, Loading, Text } from '@geti-ui/ui';
import { useLocation } from 'react-router';

import { AgentMarkdown } from './agent-markdown';
import { AgentToolCard } from './agent-tool-card';
import { AgentChatItem } from './types';
import { useAgentSession } from './use-agent-session';

import classes from './agent-drawer.module.css';

interface AgentDrawerProps {
    projectId: string;
    onClose: () => void;
}

const ChatItemView = ({
    item,
    onRespondPermission,
}: {
    item: AgentChatItem;
    onRespondPermission: (requestId: string, optionId: string | null) => void;
}) => {
    if (item.kind === 'user') {
        return <div className={classes.userBubble}>{item.text}</div>;
    }

    if (item.kind === 'assistant') {
        return (
            <div className={classes.assistantBubble}>
                {item.thought ? (
                    <details className={classes.thoughtDetails}>
                        <summary>Reasoning</summary>
                        <AgentMarkdown content={item.thought} />
                    </details>
                ) : null}
                {item.text ? <AgentMarkdown content={item.text} /> : <div>...</div>}
            </div>
        );
    }

    if (item.kind === 'tool') {
        return <AgentToolCard item={item} />;
    }

    if (item.kind === 'permission') {
        return (
            <div className={classes.permissionCard}>
                <Text>
                    <strong>Approval required:</strong> {item.title}
                </Text>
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
    const [draft, setDraft] = useState('');
    const messagesEndRef = useRef<HTMLDivElement | null>(null);

    const {
        agents,
        isLoadingAgents,
        previousSessions,
        selectedAgentId,
        sessionId,
        agentName,
        configOptions,
        items,
        isBusy,
        isStarting,
        isConnected,
        startSession,
        closeSession,
        sendPrompt,
        cancelTurn,
        respondPermission,
        setConfigOption,
    } = useAgentSession(projectId);

    const activeAgent = agents.find((a) => a.id === selectedAgentId) ?? agents[0];

    useEffect(() => {
        messagesEndRef.current?.scrollIntoView?.({ behavior: 'smooth' });
    }, [items]);

    const handleSend = () => {
        if (!draft.trim()) {
            return;
        }
        sendPrompt(draft, { page: pathname });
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
                        Agent ({sessionId ? agentName : (activeAgent?.name ?? 'OpenCode')})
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
                    ) : null}
                    <Button variant='secondary' onPress={onClose}>
                        Close
                    </Button>
                </Flex>
            </div>

            {sessionId && configOptions.length > 0 ? (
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

            <div className={classes.messages}>
                {isLoadingAgents ? (
                    <Loading mode='inline' />
                ) : !sessionId ? (
                    <Flex direction='column' gap='size-150'>
                        <Text>
                            Connect your local ACP agent to inspect this project, debug robot or camera connections, and
                            configure environments.
                        </Text>
                        {activeAgent?.status === 'available' ? (
                            <>
                                <Button
                                    variant='accent'
                                    isPending={isStarting}
                                    onPress={() => void startSession(activeAgent.id)}
                                >
                                    Start {activeAgent.name} session
                                </Button>

                                {previousSessions.length > 0 ? (
                                    <div className={classes.previousSessions}>
                                        <Heading level={5} margin={0}>
                                            Previous sessions
                                        </Heading>
                                        {previousSessions.map((prev) => (
                                            <div key={prev.session_id} className={classes.previousSessionRow}>
                                                <div className={classes.previousSessionMeta}>
                                                    <span className={classes.previousSessionTitle}>
                                                        {prev.title || prev.session_id}
                                                    </span>
                                                    {prev.updated_at ? (
                                                        <span className={classes.previousSessionDate}>
                                                            {new Date(prev.updated_at).toLocaleString()}
                                                        </span>
                                                    ) : null}
                                                </div>
                                                <Button
                                                    variant='secondary'
                                                    isPending={isStarting}
                                                    onPress={() => void startSession(activeAgent.id, prev.session_id)}
                                                >
                                                    Resume
                                                </Button>
                                            </div>
                                        ))}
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
                    <Text>
                        Session ready. Try asking: &ldquo;Check my connected cameras and serial ports, and help me set
                        up a robot environment.&rdquo;
                    </Text>
                ) : (
                    items.map((item) => (
                        <ChatItemView key={item.id} item={item} onRespondPermission={respondPermission} />
                    ))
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
