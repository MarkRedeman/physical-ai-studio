import { Suspense, useState } from 'react';

import { Button, Flex, Grid, Heading, Loading, minmax, View } from '@geti-ui/ui';
import { useNavigate } from 'react-router';

import { $api } from '../../../api/client';
import { AppFooter } from '../../../components/app-footer/app-footer';
import { useDatasetId } from '../../../features/datasets/use-dataset';
import { InlineAlert } from '../../../features/robots/setup-wizard/shared/inline-alert';
import { environmentDraft, RuntimeSessionProvider } from '../../../features/runtime-session/runtime-session-provider';
import { BackToDatasetButton, NotSaved } from '../../../features/runtime-session/workspace/back-to-dataset-button';
import { SessionWorkspace } from '../../../features/runtime-session/workspace/session-workspace';
import { paths } from '../../../paths';

/**
 * What is left once finishing went wrong: what happened, where the recording was left when that is
 * known, and a way out. Shown instead of the session, which closes as when the page is left, so
 * nothing drives the robot from here.
 */
const RecordingNotSaved = ({ notSaved }: { notSaved: NotSaved }) => {
    const { project_id } = useDatasetId();
    const navigate = useNavigate();
    const sentence = /[.!?]$/.test(notSaved.message) ? notSaved.message : `${notSaved.message}.`;

    return (
        <View padding='size-400' maxWidth='size-6000'>
            <Flex direction='column' gap='size-200'>
                <Heading level={2}>
                    {notSaved.known
                        ? 'The recording was not saved into the dataset'
                        : 'Studio could not tell whether the recording was saved'}
                </Heading>
                <InlineAlert variant={notSaved.known ? 'error' : 'warning'}>
                    {sentence}
                    {notSaved.known
                        ? ' Studio does not copy it into the dataset for you.'
                        : ' Check the dataset for the episodes you accepted.'}
                </InlineAlert>
                <Flex>
                    <Button
                        variant='secondary'
                        onPress={() =>
                            navigate(paths.project.datasets.show({ project_id, dataset_id: notSaved.dataset_id }))
                        }
                    >
                        {notSaved.known ? 'Leave' : 'Check the dataset'}
                    </Button>
                </Flex>
            </Flex>
        </View>
    );
};

const RecordingPage = () => {
    const { project_id, dataset_id } = useDatasetId();
    const [notSaved, setNotSaved] = useState<NotSaved | null>(null);
    const { data: dataset } = $api.useSuspenseQuery('get', '/api/dataset/{dataset_id}', {
        params: { path: { dataset_id } },
    });
    const { data: environment } = $api.useSuspenseQuery(
        'get',
        '/api/projects/{project_id}/environments/{environment_id}',
        {
            params: { path: { environment_id: dataset.environment_id, project_id } },
        }
    );

    if (notSaved !== null) {
        // Without the provider: the runtime session closes, as when the page is left.
        return <RecordingNotSaved notSaved={notSaved} />;
    }

    return (
        <RuntimeSessionProvider
            project_id={project_id}
            environment={environmentDraft(environment)}
            dataset_id={dataset_id}
        >
            <Grid
                areas={['content', 'footer']}
                UNSAFE_style={{ gridTemplateRows: `${minmax(0, '1fr')} var(--spectrum-global-dimension-size-400)` }}
                minHeight={0}
                height='100%'
            >
                <View gridArea='content' padding='size-200' minHeight={0} height='100%'>
                    {/* Keep suspension inside the provider so loading UI does not end the session. */}
                    <Suspense fallback={<Loading mode='inline' />}>
                        <SessionWorkspace
                            initialMode='record'
                            cancelHref={paths.project.datasets.show({ project_id, dataset_id })}
                            backButton={<BackToDatasetButton dataset_id={dataset_id} onNotSaved={setNotSaved} />}
                        />
                    </Suspense>
                </View>
                <AppFooter />
            </Grid>
        </RuntimeSessionProvider>
    );
};

export const Index = () => (
    <Suspense fallback={<Loading mode='overlay' />}>
        <RecordingPage />
    </Suspense>
);
