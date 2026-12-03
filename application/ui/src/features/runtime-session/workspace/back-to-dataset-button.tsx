import { useRef, useState } from 'react';

import { ActionButton, ProgressCircle, toast, Tooltip, TooltipTrigger } from '@geti-ui/ui';
import { ChevronLeft } from '@geti-ui/ui/icons';
import { useQueryClient } from '@tanstack/react-query';
import { useNavigate } from 'react-router';

import { paths } from '../../../paths';
import { useProjectId } from '../../projects/use-project';
import { useRuntimeSession } from '../runtime-session-provider';

/** Why finishing did not end on the dataset page, and which dataset to leave for. */
export interface NotSaved {
    message: string;
    /** The backend confirmed the recording is not in the dataset; otherwise nobody can tell whether it is. */
    known: boolean;
    dataset_id: string;
}

/**
 * Finish copying session episodes into the selected dataset before navigating away.
 *
 * Unloading the dataset copies what this session recorded into it, so waiting for that ack before
 * leaving means the dataset page shows the new episodes. One finish at a time. When the ack fails,
 * ``onNotSaved`` gets why, and the page replaces the session with what is left to do.
 */
export const BackToDatasetButton = ({
    dataset_id,
    onNotSaved,
}: {
    dataset_id: string;
    onNotSaved: (notSaved: NotSaved) => void;
}) => {
    const { project_id } = useProjectId();
    const { state, send } = useRuntimeSession();
    const queryClient = useQueryClient();
    const navigate = useNavigate();
    const [isFinishing, setIsFinishing] = useState(false);
    const inFlight = useRef(false);
    const isRecording = state?.dataset?.is_recording ?? false;

    const finish = async () => {
        if (inFlight.current || isRecording) return;
        inFlight.current = true;
        setIsFinishing(true);
        // The loaded dataset, which the side bar can swap; kept, as finishing unloads it.
        const loaded = state?.dataset?.dataset_id ?? dataset_id;
        try {
            const ack = state?.dataset != null ? await send({ command: 'unload_dataset' }) : null;
            if (ack !== null && !ack.ok) {
                // Only the backend's word that it was not saved is known loss; a closed connection or a timeout is not.
                const known = ack.error?.error_code === 'recording_not_saved';
                onNotSaved({ message: ack.error?.message ?? 'The connection was lost.', known, dataset_id: loaded });
                return; // nothing more to finish
            }
            const warning = ack?.result?.warning;
            if (typeof warning === 'string') {
                toast.info(warning);
            }
            await queryClient.invalidateQueries({ queryKey: ['get', '/api/dataset/{dataset_id}/episodes'] });
            navigate(paths.project.datasets.show({ project_id, dataset_id: loaded }));
        } finally {
            inFlight.current = false;
            setIsFinishing(false);
        }
    };

    return (
        <TooltipTrigger>
            <ActionButton
                isQuiet
                aria-label='Back to dataset'
                isDisabled={isFinishing || isRecording}
                onPress={() => void finish()}
            >
                {isFinishing ? (
                    <ProgressCircle size='S' isIndeterminate aria-label='Saving the recording' />
                ) : (
                    <ChevronLeft />
                )}
            </ActionButton>
            <Tooltip>{isRecording ? 'Save or discard this episode before leaving' : 'Back to dataset'}</Tooltip>
        </TooltipTrigger>
    );
};
