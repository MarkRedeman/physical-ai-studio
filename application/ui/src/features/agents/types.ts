export interface PermissionOption {
    option_id: string;
    name: string;
    kind: string;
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
    | {
          id: string;
          kind: 'tool';
          toolCallId: string;
          title: string;
          name?: string;
          status: string;
          rawInput?: unknown;
          rawOutput?: unknown;
      }
    | {
          id: string;
          kind: 'permission';
          requestId: string;
          title: string;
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
