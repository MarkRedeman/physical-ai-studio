import { Suspense } from 'react';

import { Grid, Loading, Tabs, View } from '@geti-ui/ui';
import { Group, Panel, Separator, useDefaultLayout } from 'react-resizable-panels';
import { Outlet, useLocation } from 'react-router';

import { AppFooter } from '../../components/app-footer/app-footer';
import { featureFlags } from '../../config/feature-flags';
import { AgentDrawer } from '../../features/agents/agent-drawer';
import { useAgentDrawer } from '../../features/agents/agent-drawer-context';
import { AppSidebar } from './app-sidebar';
import { disabledNavItemKeys } from './nav-items';

import classes from '../projects/project.layout.module.css';

const getSelectedNavKey = (pathname: string) => {
    const [, firstSegment] = pathname.split('/');

    if (firstSegment === 'plugins' && !featureFlags.plugins) {
        return 'projects';
    }

    return firstSegment || 'projects';
};

export const AppLayout = () => {
    const { pathname } = useLocation();
    const selectedKey = getSelectedNavKey(pathname);
    const { isOpen: isAgentOpen, close: closeAgent } = useAgentDrawer();
    const { defaultLayout, onLayoutChanged } = useDefaultLayout({
        id: 'app-agent-drawer',
        storage: localStorage,
    });

    return (
        <Tabs
            orientation='vertical'
            aria-label='Main navigation'
            selectedKey={selectedKey}
            disabledKeys={disabledNavItemKeys}
            minHeight={0}
            height={'100%'}
            width={'100%'}
        >
            <Grid
                areas={['sidebar content', 'footer footer']}
                rows={['minmax(0, 1fr)', 'size-400']}
                columns={['size-3000', 'minmax(0, 1fr)']}
                minHeight={0}
                height='100%'
                width={'100%'}
            >
                <AppSidebar />
                <View
                    gridArea='content'
                    minHeight={0}
                    height='100%'
                    backgroundColor={'gray-75'}
                    position={'relative'}
                    overflow='hidden'
                >
                    {isAgentOpen ? (
                        <Group
                            orientation='horizontal'
                            defaultLayout={defaultLayout}
                            onLayoutChanged={onLayoutChanged}
                            className={classes.panelGroup}
                        >
                            <Panel id='app-main' minSize='30%' className={classes.mainPanel}>
                                <View height='100%' padding={'size-300'} overflow='auto'>
                                    <Suspense fallback={<Loading mode='overlay' />}>
                                        <Outlet />
                                    </Suspense>
                                </View>
                            </Panel>
                            <Separator className={classes.separator} />
                            <Panel
                                id='app-agent-panel'
                                defaultSize='32%'
                                minSize='300px'
                                maxSize='70%'
                                className={classes.agentPanel}
                            >
                                <AgentDrawer onClose={closeAgent} />
                            </Panel>
                        </Group>
                    ) : (
                        <View height='100%' padding={'size-300'} overflow='auto'>
                            <Suspense fallback={<Loading mode='overlay' />}>
                                <Outlet />
                            </Suspense>
                        </View>
                    )}
                </View>
                <AppFooter />
            </Grid>
        </Tabs>
    );
};
