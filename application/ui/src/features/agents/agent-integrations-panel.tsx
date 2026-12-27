import { useEffect, useState } from 'react';

import { Button, Flex, Heading, Text } from '@geti-ui/ui';

import { $api } from '../../api/client';
import { SchemaAgentInfo } from '../../api/openapi-spec';
import { AgentMarkdown } from './agent-markdown';

import classes from './agent-drawer.module.css';

interface AgentIntegrationsPanelProps {
    agents: SchemaAgentInfo[];
    onDone?: () => void;
    showDoneButton?: boolean;
}

const OVMS_GUIDE_MARKDOWN = [
    'Run [`OpenVINO/Qwen3-4B-int4-ov`](https://huggingface.co/OpenVINO/Qwen3-4B-int4-ov) locally with',
    '[OpenVINO Model Server](https://docs.openvino.ai/2025/model-server/ovms_demos_continuous_batching_agent.html):',
    '',
    '```bash',
    'docker run -d --rm -p 8000:8000 \\',
    '  -v "${HOME}/models:/models:rw" \\',
    '  openvino/model_server:latest \\',
    '  --rest_port 8000 \\',
    '  --source_model OpenVINO/Qwen3-4B-int4-ov \\',
    '  --model_repository_path /models \\',
    '  --task text_generation \\',
    '  --tool_parser hermes3 \\',
    '  --target_device CPU',
    '```',
    '',
    'Use `--target_device GPU` or `NPU` on supported Intel hardware. Once running, OVMS serves the',
    'OpenAI-compatible API at `http://127.0.0.1:8000/v3` with no API key required.',
].join('\n');

export const AgentIntegrationsPanel = ({ agents, onDone, showDoneButton = false }: AgentIntegrationsPanelProps) => {
    const settingsQuery = $api.useQuery('get', '/api/settings');
    const patchSettings = $api.useMutation('patch', '/api/settings', {
        meta: {
            invalidates: [
                ['get', '/api/settings'],
                ['get', '/api/agents'],
            ],
        },
    });

    const assistantSettings = settingsQuery.data?.agents?.assistant;
    const enabledAgents =
        settingsQuery.data?.agents?.enabled_agents ?? agents.filter((a) => a.enabled).map((a) => a.id);

    const [baseUrl, setBaseUrl] = useState('http://127.0.0.1:8000/v3');
    const [model, setModel] = useState('OpenVINO/Qwen3-4B-int4-ov');
    const [apiKey, setApiKey] = useState('');
    const [savedNotice, setSavedNotice] = useState(false);

    useEffect(() => {
        if (assistantSettings) {
            setBaseUrl(assistantSettings.base_url);
            setModel(assistantSettings.model);
        }
    }, [assistantSettings]);

    const toggleAgent = async (agentId: string, currentlyEnabled: boolean) => {
        const nextEnabled = currentlyEnabled
            ? enabledAgents.filter((id) => id !== agentId)
            : [...enabledAgents.filter((id) => id !== agentId), agentId];
        await patchSettings.mutateAsync({
            body: {
                agents: {
                    enabled_agents: nextEnabled,
                    assistant: {
                        base_url: baseUrl.trim() || 'http://127.0.0.1:8000/v3',
                        model: model.trim() || 'OpenVINO/Qwen3-4B-int4-ov',
                    },
                },
            },
        });
    };

    const saveAssistantConfig = async () => {
        setSavedNotice(false);
        const nextEnabled = enabledAgents.includes('studio-assistant')
            ? enabledAgents
            : [...enabledAgents, 'studio-assistant'];
        await patchSettings.mutateAsync({
            body: {
                agents: {
                    enabled_agents: nextEnabled,
                    assistant: {
                        base_url: baseUrl.trim() || 'http://127.0.0.1:8000/v3',
                        model: model.trim() || 'OpenVINO/Qwen3-4B-int4-ov',
                        ...(apiKey.trim() ? { api_key: apiKey.trim() } : {}),
                    },
                },
            },
        });
        setApiKey('');
        setSavedNotice(true);
    };

    return (
        <Flex direction='column' gap='size-150'>
            <Flex justifyContent='space-between' alignItems='center'>
                <Heading level={5} margin={0}>
                    Agent integrations
                </Heading>
                {showDoneButton && onDone ? (
                    <Button variant='secondary' onPress={onDone}>
                        Done
                    </Button>
                ) : null}
            </Flex>
            <Text>Add the ACP agents you want to use in this workspace.</Text>

            <div className={classes.integrationsList}>
                {agents.map((agent) => {
                    const isEnabled = enabledAgents.includes(agent.id);
                    const isUnavailable = agent.status !== 'available';

                    return (
                        <div key={agent.id} className={classes.integrationCard}>
                            <Flex justifyContent='space-between' alignItems='center' gap='size-100'>
                                <Flex direction='column' minWidth={0}>
                                    <strong>{agent.name}</strong>
                                    <span className={classes.contextTag}>{agent.description}</span>
                                </Flex>
                                <Button
                                    variant={isEnabled ? 'secondary' : 'accent'}
                                    isDisabled={patchSettings.isPending || (!isEnabled && isUnavailable)}
                                    onPress={() => void toggleAgent(agent.id, isEnabled)}
                                >
                                    {isEnabled ? 'Remove' : 'Add'}
                                </Button>
                            </Flex>
                            {isUnavailable && agent.status_detail ? (
                                <span className={classes.contextTag}>{agent.status_detail}</span>
                            ) : null}

                            {agent.id === 'studio-assistant' ? (
                                <div className={classes.assistantConfig}>
                                    <label className={classes.agentPickerField}>
                                        <span className={classes.configLabel}>OpenAI-compatible Base URL (OVMS)</span>
                                        <input
                                            aria-label='Base URL'
                                            className={classes.textInput}
                                            value={baseUrl}
                                            onChange={(e) => {
                                                setBaseUrl(e.target.value);
                                                setSavedNotice(false);
                                            }}
                                            placeholder='http://127.0.0.1:8000/v3'
                                        />
                                    </label>
                                    <label className={classes.agentPickerField}>
                                        <span className={classes.configLabel}>Model</span>
                                        <input
                                            aria-label='Default model'
                                            className={classes.textInput}
                                            value={model}
                                            onChange={(e) => {
                                                setModel(e.target.value);
                                                setSavedNotice(false);
                                            }}
                                            placeholder='OpenVINO/Qwen3-4B-int4-ov'
                                        />
                                    </label>
                                    <label className={classes.agentPickerField}>
                                        <span className={classes.configLabel}>API Key (optional for local OVMS)</span>
                                        <input
                                            aria-label='API Key'
                                            type='password'
                                            className={classes.textInput}
                                            value={apiKey}
                                            onChange={(e) => {
                                                setApiKey(e.target.value);
                                                setSavedNotice(false);
                                            }}
                                            placeholder={assistantSettings?.api_key ? '•••••••• (saved)' : 'Optional'}
                                        />
                                    </label>
                                    <Flex alignItems='center' justifyContent='space-between' gap='size-100'>
                                        <Button
                                            variant='accent'
                                            isPending={patchSettings.isPending}
                                            onPress={() => void saveAssistantConfig()}
                                        >
                                            Save assistant settings
                                        </Button>
                                        {savedNotice ? <span className={classes.contextTag}>Saved</span> : null}
                                    </Flex>

                                    <details className={classes.ovmsGuide}>
                                        <summary>How to run Qwen3-4B locally with OpenVINO Model Server</summary>
                                        <AgentMarkdown content={OVMS_GUIDE_MARKDOWN} />
                                    </details>
                                </div>
                            ) : null}
                        </div>
                    );
                })}
            </div>
        </Flex>
    );
};
