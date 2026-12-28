import { Suspense } from 'react';

import { Loading } from '@geti-ui/ui';
import { Group, Panel, Separator, useDefaultLayout } from 'react-resizable-panels';
import { Outlet } from 'react-router';

import { useOptionalProjectId } from '../projects/use-project';
import { AgentDrawer } from './agent-drawer';
import { useAgentDrawer } from './agent-drawer-context';

import classes from './agent-shell-layout.module.css';

export const AgentShellLayout = () => {
    const { project_id } = useOptionalProjectId();
    const { isOpen, close } = useAgentDrawer();
    const { defaultLayout, onLayoutChanged } = useDefaultLayout({
        id: 'studio-agent-panel',
        storage: localStorage,
    });

    if (!isOpen) {
        return (
            <Suspense fallback={<Loading mode='fullscreen' />}>
                <Outlet />
            </Suspense>
        );
    }

    return (
        <Group
            orientation='horizontal'
            defaultLayout={defaultLayout}
            onLayoutChanged={onLayoutChanged}
            className={classes.panelGroup}
        >
            <Panel id='studio-app-main' minSize='30%' className={classes.mainPanel}>
                <Suspense fallback={<Loading mode='fullscreen' />}>
                    <Outlet />
                </Suspense>
            </Panel>
            <Separator className={classes.separator} />
            <Panel
                id='studio-agent-panel'
                defaultSize='30%'
                minSize='300px'
                maxSize='65%'
                className={classes.agentPanel}
            >
                <AgentDrawer projectId={project_id} onClose={close} />
            </Panel>
        </Group>
    );
};
