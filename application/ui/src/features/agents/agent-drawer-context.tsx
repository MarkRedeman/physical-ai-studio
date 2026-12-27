import { createContext, ReactNode, useCallback, useContext, useMemo, useState } from 'react';

interface AgentDrawerContextValue {
    isOpen: boolean;
    open: () => void;
    close: () => void;
    toggle: () => void;
    pendingPrompt: string | null;
    clearPendingPrompt: () => void;
    askAgent: (prompt: string) => void;
}

const defaultContext: AgentDrawerContextValue = {
    isOpen: false,
    open: () => undefined,
    close: () => undefined,
    toggle: () => undefined,
    pendingPrompt: null,
    clearPendingPrompt: () => undefined,
    askAgent: () => undefined,
};

const AgentDrawerContext = createContext<AgentDrawerContextValue>(defaultContext);

export const AgentDrawerProvider = ({ children }: { children: ReactNode }) => {
    const [isOpen, setIsOpen] = useState(false);
    const [pendingPrompt, setPendingPrompt] = useState<string | null>(null);

    const open = useCallback(() => setIsOpen(true), []);
    const close = useCallback(() => setIsOpen(false), []);
    const toggle = useCallback(() => setIsOpen((prev) => !prev), []);
    const clearPendingPrompt = useCallback(() => setPendingPrompt(null), []);

    const askAgent = useCallback((prompt: string) => {
        setPendingPrompt(prompt);
        setIsOpen(true);
    }, []);

    const value = useMemo(
        () => ({
            isOpen,
            open,
            close,
            toggle,
            pendingPrompt,
            clearPendingPrompt,
            askAgent,
        }),
        [askAgent, clearPendingPrompt, close, isOpen, open, pendingPrompt, toggle]
    );

    return <AgentDrawerContext.Provider value={value}>{children}</AgentDrawerContext.Provider>;
};

export const useAgentDrawer = () => useContext(AgentDrawerContext);
