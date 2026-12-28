import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { useQueryClient } from '@tanstack/react-query';
import useWebSocket, { ReadyState } from 'react-use-websocket';

import { $api, fetchClient } from '../../api/client';
import {
    AgentChatItem,
    AgentConfigOption,
    AgentServerEventMessage,
    PermissionOption,
    ToolCallContentItem,
} from './types';

function asString(value: unknown, fallback = ''): string {
    return typeof value === 'string' ? value : fallback;
}

function asConfigOptions(value: unknown): AgentConfigOption[] {
    if (!Array.isArray(value)) {
        return [];
    }
    const result: AgentConfigOption[] = [];
    for (const entry of value) {
        if (typeof entry !== 'object' || entry === null) {
            continue;
        }
        const record = entry as Record<string, unknown>;
        if (
            typeof record.id !== 'string' ||
            typeof record.name !== 'string' ||
            typeof record.current_value !== 'string' ||
            !Array.isArray(record.options)
        ) {
            continue;
        }
        const options = record.options
            .filter((opt): opt is Record<string, unknown> => typeof opt === 'object' && opt !== null)
            .filter((opt) => typeof opt.value === 'string' && typeof opt.name === 'string')
            .map((opt) => ({
                value: opt.value as string,
                name: opt.name as string,
                description: typeof opt.description === 'string' ? opt.description : null,
            }));
        result.push({
            id: record.id,
            name: record.name,
            category: typeof record.category === 'string' ? record.category : null,
            current_value: record.current_value,
            options,
        });
    }
    return result;
}

function asToolContent(value: unknown): ToolCallContentItem[] {
    if (!Array.isArray(value)) {
        return [];
    }
    const items: ToolCallContentItem[] = [];
    for (const entry of value) {
        if (typeof entry !== 'object' || entry === null) {
            continue;
        }
        const record = entry as Record<string, unknown>;
        if (record.type === 'diff' && typeof record.path === 'string' && typeof record.new_text === 'string') {
            items.push({
                type: 'diff',
                path: record.path,
                old_text: typeof record.old_text === 'string' ? record.old_text : null,
                new_text: record.new_text,
            });
        } else if (record.type === 'text' && typeof record.text === 'string') {
            items.push({ type: 'text', text: record.text });
        }
    }
    return items;
}

function asPermissionOptions(value: unknown): PermissionOption[] {
    if (!Array.isArray(value)) {
        return [];
    }
    return value
        .filter((item): item is Record<string, unknown> => typeof item === 'object' && item !== null)
        .map((item) => ({
            option_id: asString(item.option_id),
            name: asString(item.name, asString(item.option_id)),
            kind: asString(item.kind),
        }))
        .filter((item) => item.option_id.length > 0);
}

export const useAgentSession = (projectId?: string, currentPage?: string) => {
    const queryClient = useQueryClient();
    const [selectedAgentId, setSelectedAgentId] = useState<string>('opencode');
    const [sessionId, setSessionId] = useState<string | null>(null);
    const [agentName, setAgentName] = useState<string>('OpenCode');
    const [configOptions, setConfigOptions] = useState<AgentConfigOption[]>([]);
    const [items, setItems] = useState<AgentChatItem[]>([]);
    const [isBusy, setIsBusy] = useState(false);
    const [startingTarget, setStartingTarget] = useState<string | null>(null);
    const [deletingSessionId, setDeletingSessionId] = useState<string | null>(null);
    const autoReattachedRef = useRef(false);

    const agentsQuery = $api.useQuery('get', '/api/agents');
    const allAgents = useMemo(() => agentsQuery.data ?? [], [agentsQuery.data]);
    const enabledAgents = useMemo(() => allAgents.filter((agent) => agent.enabled), [allAgents]);
    const effectiveAgentId = enabledAgents.some((agent) => agent.id === selectedAgentId)
        ? selectedAgentId
        : (enabledAgents[0]?.id ?? selectedAgentId);

    const activeAgentAvailable = enabledAgents.some(
        (agent) => agent.id === effectiveAgentId && agent.status === 'available'
    );

    const projectActiveSessionsQuery = $api.useQuery(
        'get',
        '/api/projects/{project_id}/agents/sessions',
        { params: { path: { project_id: projectId ?? '' } } },
        { enabled: Boolean(projectId) && sessionId === null }
    );
    const globalActiveSessionsQuery = $api.useQuery(
        'get',
        '/api/agents/sessions',
        {},
        { enabled: !projectId && sessionId === null }
    );
    const activeSessions = projectId ? projectActiveSessionsQuery.data : globalActiveSessionsQuery.data;

    useEffect(() => {
        if (autoReattachedRef.current || sessionId !== null) {
            return;
        }
        const live = (activeSessions ?? []).find((s) => s.status !== 'closed' && s.status !== 'error');
        if (live) {
            autoReattachedRef.current = true;
            setSelectedAgentId(live.agent_id);
            setAgentName(live.agent_name);
            setConfigOptions(asConfigOptions(live.config_options));
            setSessionId(live.id);
        }
    }, [activeSessions, sessionId]);

    const projectPreviousSessionsQuery = $api.useQuery(
        'get',
        '/api/projects/{project_id}/agents/previous-sessions',
        {
            params: {
                path: { project_id: projectId ?? '' },
                query: { agent_id: effectiveAgentId },
            },
        },
        { enabled: Boolean(projectId) && activeAgentAvailable && sessionId === null }
    );
    const globalPreviousSessionsQuery = $api.useQuery(
        'get',
        '/api/agents/previous-sessions',
        { params: { query: { agent_id: effectiveAgentId } } },
        { enabled: !projectId && activeAgentAvailable && sessionId === null }
    );
    const previousSessions = projectId
        ? (projectPreviousSessionsQuery.data ?? [])
        : (globalPreviousSessionsQuery.data ?? []);
    const isLoadingPreviousSessions = projectId
        ? projectPreviousSessionsQuery.isPending
        : globalPreviousSessionsQuery.isPending;

    const createProjectSessionMutation = $api.useMutation('post', '/api/projects/{project_id}/agents/sessions');
    const createGlobalSessionMutation = $api.useMutation('post', '/api/agents/sessions');
    const closeGlobalSessionMutation = $api.useMutation('delete', '/api/agents/sessions/{session_id}');
    const deleteProjectPreviousMutation = $api.useMutation(
        'delete',
        '/api/projects/{project_id}/agents/previous-sessions/{acp_session_id}'
    );
    const deleteGlobalPreviousMutation = $api.useMutation('delete', '/api/agents/previous-sessions/{acp_session_id}');

    const wsUrl = useMemo(() => {
        if (!sessionId) {
            return null;
        }
        // Keep the WebSocket URL stable across project navigation so the session never drops.
        return fetchClient.PATH('/api/agents/sessions/{session_id}/ws', {
            params: { path: { session_id: sessionId } },
        });
    }, [sessionId]);

    const invalidateStudioResources = useCallback(
        (resources: unknown) => {
            if (!Array.isArray(resources)) {
                return;
            }
            for (const resource of resources) {
                if (resource === 'projects') {
                    void queryClient.invalidateQueries({ queryKey: ['get', '/api/projects'] });
                } else if (projectId && resource === 'robots') {
                    void queryClient.invalidateQueries({
                        queryKey: [
                            'get',
                            '/api/projects/{project_id}/robots',
                            { params: { path: { project_id: projectId } } },
                        ],
                    });
                } else if (projectId && resource === 'cameras') {
                    void queryClient.invalidateQueries({
                        queryKey: [
                            'get',
                            '/api/projects/{project_id}/cameras',
                            { params: { path: { project_id: projectId } } },
                        ],
                    });
                } else if (projectId && resource === 'environments') {
                    void queryClient.invalidateQueries({
                        queryKey: [
                            'get',
                            '/api/projects/{project_id}/environments',
                            { params: { path: { project_id: projectId } } },
                        ],
                    });
                }
            }
        },
        [projectId, queryClient]
    );

    const handleServerEvent = useCallback(
        (event: AgentServerEventMessage) => {
            const { type, data } = event;

            if (type === 'session_ready') {
                const options = asConfigOptions(data.config_options);
                if (options.length > 0) {
                    setConfigOptions(options);
                }
                if (typeof data.status === 'string') {
                    setIsBusy(data.status === 'busy');
                }
                return;
            }

            if (type === 'config_options_update') {
                setConfigOptions(asConfigOptions(data.config_options));
                return;
            }

            if (type === 'user_message_chunk') {
                const text = asString(data.text);
                if (!text) return;
                setItems((prev) => {
                    const last = prev.at(-1);
                    if (last && last.kind === 'user') {
                        return [...prev.slice(0, -1), { ...last, text: last.text + text }];
                    }
                    return [...prev, { id: `user-${Date.now()}-${prev.length}`, kind: 'user', text }];
                });
                return;
            }

            if (type === 'agent_message_chunk') {
                const text = asString(data.text);
                if (!text) return;
                setItems((prev) => {
                    const last = prev.at(-1);
                    if (last && last.kind === 'assistant') {
                        return [...prev.slice(0, -1), { ...last, text: last.text + text }];
                    }
                    return [...prev, { id: `msg-${Date.now()}-${prev.length}`, kind: 'assistant', text, thought: '' }];
                });
                return;
            }

            if (type === 'agent_thought_chunk') {
                const text = asString(data.text);
                if (!text) return;
                setItems((prev) => {
                    const last = prev.at(-1);
                    if (last && last.kind === 'assistant') {
                        return [...prev.slice(0, -1), { ...last, thought: last.thought + text }];
                    }
                    return [
                        ...prev,
                        { id: `msg-${Date.now()}-${prev.length}`, kind: 'assistant', text: '', thought: text },
                    ];
                });
                return;
            }

            if (type === 'tool_call_start') {
                const toolCallId = asString(data.tool_call_id, `tc-${Date.now()}`);
                const title = asString(data.title, asString(data.name, 'Tool call'));
                const content = asToolContent(data.content);
                setItems((prev) => [
                    ...prev,
                    {
                        id: `tool-${toolCallId}-${prev.length}`,
                        kind: 'tool',
                        toolCallId,
                        title,
                        name: typeof data.name === 'string' ? data.name : undefined,
                        toolKind: typeof data.kind === 'string' ? data.kind : undefined,
                        status: asString(data.status, 'in_progress'),
                        rawInput: data.raw_input,
                        rawOutput: data.raw_output,
                        content: content.length > 0 ? content : undefined,
                    },
                ]);
                return;
            }

            if (type === 'tool_call_progress') {
                const toolCallId = asString(data.tool_call_id, `tc-${Date.now()}`);
                const nextContent = asToolContent(data.content);
                setItems((prev) => {
                    const exists = prev.some((item) => item.kind === 'tool' && item.toolCallId === toolCallId);
                    if (!exists) {
                        return [
                            ...prev,
                            {
                                id: `tool-${toolCallId}-${prev.length}`,
                                kind: 'tool',
                                toolCallId,
                                title: asString(data.title, asString(data.name, 'Tool call')),
                                name: typeof data.name === 'string' ? data.name : undefined,
                                toolKind: typeof data.kind === 'string' ? data.kind : undefined,
                                status: asString(data.status, 'completed'),
                                rawInput: data.raw_input,
                                rawOutput: data.raw_output,
                                content: nextContent.length > 0 ? nextContent : undefined,
                            },
                        ];
                    }
                    return prev.map((item) => {
                        if (item.kind !== 'tool' || item.toolCallId !== toolCallId) {
                            return item;
                        }
                        return {
                            ...item,
                            title: asString(data.title, item.title),
                            name: typeof data.name === 'string' ? data.name : item.name,
                            toolKind: typeof data.kind === 'string' ? data.kind : item.toolKind,
                            status: asString(data.status, item.status),
                            rawInput:
                                data.raw_input !== undefined && data.raw_input !== null
                                    ? data.raw_input
                                    : item.rawInput,
                            rawOutput:
                                data.raw_output !== undefined && data.raw_output !== null
                                    ? data.raw_output
                                    : item.rawOutput,
                            content: nextContent.length > 0 ? nextContent : item.content,
                        };
                    });
                });
                return;
            }

            if (type === 'permission_request') {
                const requestId = asString(data.request_id);
                if (!requestId) return;
                setItems((prev) => [
                    ...prev,
                    {
                        id: `perm-${requestId}`,
                        kind: 'permission',
                        requestId,
                        title: asString(data.title, 'Permission requested'),
                        rawInput: data.raw_input,
                        options: asPermissionOptions(data.options),
                        resolved: false,
                    },
                ]);
                return;
            }

            if (type === 'turn_complete') {
                setIsBusy(false);
                return;
            }

            if (type === 'studio_invalidate') {
                invalidateStudioResources(data.resources);
                return;
            }

            if (type === 'error') {
                setIsBusy(false);
                setItems((prev) => [
                    ...prev,
                    {
                        id: `err-${Date.now()}-${prev.length}`,
                        kind: 'error',
                        message: asString(data.message, 'Agent error'),
                    },
                ]);
            }
        },
        [invalidateStudioResources]
    );

    const { sendJsonMessage, readyState } = useWebSocket(wsUrl, {
        shouldReconnect: () => false,
        onClose: () => {
            setIsBusy(false);
        },
        onError: () => {
            setIsBusy(false);
        },
        onMessage: (messageEvent) => {
            try {
                const parsed: unknown = JSON.parse(String(messageEvent.data));
                if (typeof parsed === 'object' && parsed !== null && 'type' in parsed) {
                    handleServerEvent(parsed as AgentServerEventMessage);
                }
            } catch {
                // Ignore malformed frames
            }
        },
    });

    const lastSyncedContextRef = useRef<string | null>(null);
    useEffect(() => {
        if (!sessionId || readyState !== ReadyState.OPEN) {
            lastSyncedContextRef.current = null;
            return;
        }
        const key = `${sessionId}|${projectId ?? ''}|${currentPage ?? ''}`;
        if (lastSyncedContextRef.current === key) {
            return;
        }
        lastSyncedContextRef.current = key;
        sendJsonMessage({
            type: 'set_context',
            project_id: projectId ?? null,
            page: currentPage ?? null,
        });
    }, [currentPage, projectId, readyState, sendJsonMessage, sessionId]);

    const startSession = useCallback(
        async (agentId = effectiveAgentId, resumeSessionId?: string) => {
            setItems([]);
            setIsBusy(false);
            setStartingTarget(resumeSessionId ?? 'new');
            try {
                const body = {
                    agent_id: agentId,
                    ...(resumeSessionId ? { resume_session_id: resumeSessionId } : {}),
                };
                const created = projectId
                    ? await createProjectSessionMutation.mutateAsync({
                          params: { path: { project_id: projectId } },
                          body,
                      })
                    : await createGlobalSessionMutation.mutateAsync({ body });
                setSelectedAgentId(created.agent_id);
                setAgentName(created.agent_name);
                setConfigOptions(asConfigOptions(created.config_options));
                setSessionId(created.id);
            } finally {
                setStartingTarget(null);
            }
        },
        [createGlobalSessionMutation, createProjectSessionMutation, effectiveAgentId, projectId]
    );

    const deletePreviousSession = useCallback(
        async (acpSessionId: string, agentId = effectiveAgentId) => {
            setDeletingSessionId(acpSessionId);
            try {
                if (projectId) {
                    await deleteProjectPreviousMutation.mutateAsync({
                        params: {
                            path: { project_id: projectId, acp_session_id: acpSessionId },
                            query: { agent_id: agentId },
                        },
                    });
                    void queryClient.invalidateQueries({
                        queryKey: [
                            'get',
                            '/api/projects/{project_id}/agents/previous-sessions',
                            { params: { path: { project_id: projectId }, query: { agent_id: agentId } } },
                        ],
                    });
                } else {
                    await deleteGlobalPreviousMutation.mutateAsync({
                        params: {
                            path: { acp_session_id: acpSessionId },
                            query: { agent_id: agentId },
                        },
                    });
                    void queryClient.invalidateQueries({
                        queryKey: [
                            'get',
                            '/api/agents/previous-sessions',
                            { params: { query: { agent_id: agentId } } },
                        ],
                    });
                }
            } finally {
                setDeletingSessionId(null);
            }
        },
        [deleteGlobalPreviousMutation, deleteProjectPreviousMutation, effectiveAgentId, projectId, queryClient]
    );

    const closeSession = useCallback(async () => {
        if (!sessionId) {
            return;
        }
        const current = sessionId;
        setSessionId(null);
        setConfigOptions([]);
        setIsBusy(false);
        await closeGlobalSessionMutation.mutateAsync({
            params: { path: { session_id: current } },
        });
        if (projectId) {
            void queryClient.invalidateQueries({
                queryKey: [
                    'get',
                    '/api/projects/{project_id}/agents/previous-sessions',
                    { params: { path: { project_id: projectId }, query: { agent_id: effectiveAgentId } } },
                ],
            });
        } else {
            void queryClient.invalidateQueries({
                queryKey: [
                    'get',
                    '/api/agents/previous-sessions',
                    { params: { query: { agent_id: effectiveAgentId } } },
                ],
            });
        }
    }, [closeGlobalSessionMutation, effectiveAgentId, projectId, queryClient, sessionId]);

    const sendPrompt = useCallback(
        (text: string, context: Record<string, string | undefined> = {}) => {
            const trimmed = text.trim();
            if (!trimmed || !sessionId || readyState !== ReadyState.OPEN) {
                return;
            }
            setItems((prev) => [...prev, { id: `user-${Date.now()}-${prev.length}`, kind: 'user', text: trimmed }]);
            setIsBusy(true);
            sendJsonMessage({
                type: 'prompt',
                text: trimmed,
                context,
            });
        },
        [readyState, sendJsonMessage, sessionId]
    );

    const cancelTurn = useCallback(() => {
        if (!sessionId || readyState !== ReadyState.OPEN) {
            return;
        }
        sendJsonMessage({ type: 'cancel' });
    }, [readyState, sendJsonMessage, sessionId]);

    const respondPermission = useCallback(
        (requestId: string, optionId: string | null) => {
            if (!sessionId || readyState !== ReadyState.OPEN) {
                return;
            }
            sendJsonMessage({
                type: 'permission_response',
                request_id: requestId,
                option_id: optionId,
            });
            setItems((prev) =>
                prev.map((item) =>
                    item.kind === 'permission' && item.requestId === requestId
                        ? { ...item, resolved: true, resolvedOptionId: optionId }
                        : item
                )
            );
        },
        [readyState, sendJsonMessage, sessionId]
    );

    const setConfigOption = useCallback(
        (configId: string, value: string) => {
            if (!sessionId || readyState !== ReadyState.OPEN) {
                return;
            }
            setConfigOptions((prev) =>
                prev.map((opt) => (opt.id === configId ? { ...opt, current_value: value } : opt))
            );
            sendJsonMessage({
                type: 'set_config_option',
                config_id: configId,
                value,
            });
        },
        [readyState, sendJsonMessage, sessionId]
    );

    return {
        agents: allAgents,
        enabledAgents,
        isLoadingAgents: agentsQuery.isPending,
        previousSessions,
        isLoadingPreviousSessions,
        selectedAgentId: effectiveAgentId,
        setSelectedAgentId,
        sessionId,
        agentName,
        configOptions,
        items,
        isBusy,
        startingTarget,
        deletingSessionId,
        startError: projectId ? createProjectSessionMutation.error : createGlobalSessionMutation.error,
        isConnected: readyState === ReadyState.OPEN,
        startSession,
        deletePreviousSession,
        closeSession,
        sendPrompt,
        cancelTurn,
        respondPermission,
        setConfigOption,
    };
};
