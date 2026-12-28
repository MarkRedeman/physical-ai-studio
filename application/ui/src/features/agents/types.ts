export interface PermissionOption {
    option_id: string;
    name: string;
    kind: string;
}

export interface AgentConfigOptionChoice {
    value: string;
    name: string;
    description?: string | null;
}

export interface AgentConfigOption {
    id: string;
    name: string;
    category?: string | null;
    current_value: string;
    options: AgentConfigOptionChoice[];
}

export interface ToolDiffContent {
    type: 'diff';
    path: string;
    old_text?: string | null;
    new_text: string;
}

export interface ToolTextContent {
    type: 'text';
    text: string;
}

export type ToolCallContentItem = ToolDiffContent | ToolTextContent;

export interface ToolChatItem {
    id: string;
    kind: 'tool';
    toolCallId: string;
    title: string;
    name?: string;
    toolKind?: string;
    status: string;
    rawInput?: unknown;
    rawOutput?: unknown;
    content?: ToolCallContentItem[];
}

export type AgentChatItem =
    | {
          id: string;
          kind: 'user';
          text: string;
      }
    | {
          id: string;
          kind: 'assistant';
          text: string;
          thought: string;
      }
    | ToolChatItem
    | {
          id: string;
          kind: 'permission';
          requestId: string;
          title: string;
          rawInput?: unknown;
          options: PermissionOption[];
          resolvedOptionId?: string | null;
          resolved: boolean;
      }
    | {
          id: string;
          kind: 'error';
          message: string;
      };

export interface AgentServerEventMessage {
    type:
        | 'session_ready'
        | 'config_options_update'
        | 'user_message_chunk'
        | 'agent_message_chunk'
        | 'agent_thought_chunk'
        | 'tool_call_start'
        | 'tool_call_progress'
        | 'permission_request'
        | 'turn_complete'
        | 'studio_invalidate'
        | 'error';
    data: Record<string, unknown>;
}
