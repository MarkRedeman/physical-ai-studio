import { useState } from 'react';

import { Loading } from '@geti-ui/ui';
import { clsx } from 'clsx';
import Markdown from 'react-markdown';
import { Link } from 'react-router';
import remarkGfm from 'remark-gfm';

import { $api } from '../../api/client';
import { paths } from '../../paths';
import { isSimulationCamera, StreamedCamera } from '../cameras/camera-format';
import { WebsocketCamera } from '../cameras/websocket-camera';
import { useOptionalProjectId } from '../projects/use-project';

import classes from './agent-studio-card.module.css';

export type StudioEntityType = 'project' | 'robot' | 'camera' | 'environment' | 'dataset' | 'model' | 'documentation';

export interface StudioCardData {
    type: StudioEntityType;
    id?: string;
    project_id?: string;
    path?: string;
    content?: string;
    url?: string;
    edit_url?: string;
    name: string;
    subtitle?: string;
    status?: string;
    driver?: string;
    hardware_name?: string | null;
    fingerprint?: Record<string, unknown> | null;
    payload?: Record<string, unknown>;
    details?: Record<string, string | number | boolean | null | undefined>;
}

const VALID_TYPES = new Set<StudioEntityType>([
    'project',
    'robot',
    'camera',
    'environment',
    'dataset',
    'model',
    'documentation',
]);

const ACCENT_CLASS: Record<StudioEntityType, string> = {
    project: classes.accentProject,
    robot: classes.accentRobot,
    camera: classes.accentCamera,
    environment: classes.accentEnvironment,
    dataset: classes.accentDataset,
    model: classes.accentModel,
    documentation: classes.accentDocumentation,
};

function asOptionalString(value: unknown): string | undefined {
    return typeof value === 'string' && value.trim() ? value.trim() : undefined;
}

function normalizeCard(raw: unknown): StudioCardData | null {
    if (typeof raw !== 'object' || raw === null) {
        return null;
    }
    const rec = raw as Record<string, unknown>;
    const rawType = typeof rec.type === 'string' ? rec.type.toLowerCase() : '';
    if (!VALID_TYPES.has(rawType as StudioEntityType)) {
        return null;
    }
    const docPath = asOptionalString(rec.path);
    const name = asOptionalString(rec.name) ?? asOptionalString(rec.title) ?? docPath;
    if (!name) {
        return null;
    }

    const subtitle =
        asOptionalString(rec.subtitle) ??
        asOptionalString(rec.robot_type) ??
        asOptionalString(rec.driver) ??
        asOptionalString(rec.policy) ??
        asOptionalString(rec.task) ??
        (rawType === 'documentation' ? docPath : undefined);

    const status = asOptionalString(rec.status) ?? asOptionalString(rec.connection_status);

    const details: Record<string, string | number | boolean | null | undefined> = {};
    if (typeof rec.details === 'object' && rec.details !== null && !Array.isArray(rec.details)) {
        for (const [k, v] of Object.entries(rec.details as Record<string, unknown>)) {
            if (typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean') {
                details[k] = v;
            }
        }
    }
    for (const key of ['port', 'hardware_name', 'episodes', 'frames', 'fps', 'loss', 'robots', 'cameras']) {
        const val = rec[key];
        if ((typeof val === 'string' || typeof val === 'number') && !(key in details)) {
            details[key] = val;
        }
    }

    const fingerprint =
        typeof rec.fingerprint === 'object' && rec.fingerprint !== null && !Array.isArray(rec.fingerprint)
            ? (rec.fingerprint as Record<string, unknown>)
            : null;
    const payload =
        typeof rec.payload === 'object' && rec.payload !== null && !Array.isArray(rec.payload)
            ? (rec.payload as Record<string, unknown>)
            : undefined;

    return {
        type: rawType as StudioEntityType,
        id: asOptionalString(rec.id),
        project_id: asOptionalString(rec.project_id),
        path: docPath,
        content: asOptionalString(rec.content),
        url: asOptionalString(rec.url),
        edit_url: asOptionalString(rec.edit_url),
        name,
        subtitle,
        status,
        driver: asOptionalString(rec.driver),
        hardware_name: asOptionalString(rec.hardware_name) ?? null,
        fingerprint,
        payload,
        details: Object.keys(details).length > 0 ? details : undefined,
    };
}

function getCardLinks(card: StudioCardData, activeProjectId?: string): Array<{ label: string; to: string }> {
    const projectId = card.project_id ?? activeProjectId;
    if (card.type === 'project' && card.id) {
        return [{ label: 'Open project', to: paths.project.index({ project_id: card.id }) }];
    }
    if (projectId) {
        if (card.type === 'robot' && card.id) {
            return [
                { label: 'Show', to: paths.project.robots.show({ project_id: projectId, robot_id: card.id }) },
                { label: 'Edit', to: paths.project.robots.edit({ project_id: projectId, robot_id: card.id }) },
            ];
        }
        if (card.type === 'camera' && card.id) {
            return [
                { label: 'Show', to: paths.project.cameras.show({ project_id: projectId, camera_id: card.id }) },
                { label: 'Edit', to: paths.project.cameras.edit({ project_id: projectId, camera_id: card.id }) },
            ];
        }
        if (card.type === 'environment' && card.id) {
            return [
                {
                    label: 'Show',
                    to: paths.project.environments.show({ project_id: projectId, environment_id: card.id }),
                },
                {
                    label: 'Edit',
                    to: paths.project.environments.edit({ project_id: projectId, environment_id: card.id }),
                },
            ];
        }
        if (card.type === 'dataset' && card.id) {
            return [{ label: 'Show', to: paths.project.datasets.show({ project_id: projectId, dataset_id: card.id }) }];
        }
        if (card.type === 'model') {
            return [{ label: 'View models', to: paths.project.models.index({ project_id: projectId }) }];
        }
    }

    const fallbackLinks: Array<{ label: string; to: string }> = [];
    if (card.url && card.url.startsWith('/') && !card.url.startsWith('//')) {
        fallbackLinks.push({ label: 'Show', to: card.url });
    }
    if (card.edit_url && card.edit_url.startsWith('/') && !card.edit_url.startsWith('//')) {
        fallbackLinks.push({ label: 'Edit', to: card.edit_url });
    }
    return fallbackLinks;
}

function getStatusClass(status: string): string {
    const normalized = status.toLowerCase();
    if (['online', 'available', 'ready', 'completed'].includes(normalized)) {
        return classes.statusPositive;
    }
    if (['offline', 'failed', 'error', 'unavailable'].includes(normalized)) {
        return classes.statusNegative;
    }
    return classes.statusNotice;
}

function buildInlineStreamedCamera(card: StudioCardData): StreamedCamera | null {
    if (!card.driver || card.driver === 'simulation' || !card.fingerprint) {
        return null;
    }
    const basePayload = card.payload ?? {};
    const width = typeof basePayload.width === 'number' ? basePayload.width : 640;
    const height = typeof basePayload.height === 'number' ? basePayload.height : 480;
    const fps = typeof basePayload.fps === 'number' ? basePayload.fps : 30;
    return {
        id: card.id ?? 'preview',
        name: card.name,
        driver: card.driver,
        hardware_name: card.hardware_name ?? card.name,
        fingerprint: card.fingerprint,
        payload: { ...basePayload, width, height, fps },
    } as StreamedCamera;
}

const ConfiguredCameraPreview = ({ projectId, cameraId }: { projectId: string; cameraId: string }) => {
    const { data, isPending, isError } = $api.useQuery('get', '/api/projects/{project_id}/cameras/{camera_id}', {
        params: { path: { project_id: projectId, camera_id: cameraId } },
    });

    if (isPending) {
        return (
            <div className={classes.previewFrame}>
                <Loading mode='inline' />
            </div>
        );
    }
    if (isError || !data) {
        return <div className={classes.previewFallback}>Could not load camera configuration.</div>;
    }
    if (isSimulationCamera(data)) {
        return (
            <div className={classes.previewFallback}>Simulation cameras stream while the simulation is running.</div>
        );
    }
    return (
        <div className={classes.previewFrame}>
            <WebsocketCamera camera={data} />
        </div>
    );
};

export const StudioCardDocumentation = ({ card }: { card: StudioCardData }) => {
    const [expanded, setExpanded] = useState(true);
    const shouldFetch = Boolean(card.path) && !card.content;
    const { data, isPending, isError } = $api.useQuery(
        'get',
        '/api/agents/docs',
        { params: { query: { path: card.path ?? '' } } },
        { enabled: shouldFetch }
    );

    const title = data?.title ?? card.name;
    const markdown = card.content ?? data?.content ?? null;
    const externalUrl = data?.url ?? (card.url?.startsWith('http') ? card.url : undefined);

    return (
        <div className={clsx(classes.card, classes.accentDocumentation)} data-testid='studio-card-documentation'>
            <div className={classes.topRow}>
                <div className={classes.badges}>
                    <span className={classes.typeBadge}>documentation</span>
                </div>
                <button type='button' className={classes.actionButton} onClick={() => setExpanded((prev) => !prev)}>
                    {expanded ? 'Collapse' : 'Read doc'}
                </button>
            </div>

            <div className={classes.title}>{title}</div>
            {card.path ? <div className={classes.subtitle}>{card.path}</div> : null}

            {expanded ? (
                <div className={classes.docBody}>
                    {isPending && shouldFetch ? (
                        <Loading mode='inline' />
                    ) : markdown ? (
                        <Markdown remarkPlugins={[remarkGfm]}>{markdown}</Markdown>
                    ) : isError ? (
                        <div className={classes.previewFallback}>
                            Could not load local documentation file &ldquo;{card.path}&rdquo;.
                        </div>
                    ) : null}
                </div>
            ) : null}

            {externalUrl ? (
                <div className={classes.actions}>
                    <a href={externalUrl} target='_blank' rel='noopener noreferrer' className={classes.actionLink}>
                        Open on GitHub
                    </a>
                </div>
            ) : null}
        </div>
    );
};

const SingleStudioCard = ({ card, activeProjectId }: { card: StudioCardData; activeProjectId?: string }) => {
    const [showPreview, setShowPreview] = useState(false);

    if (card.type === 'documentation') {
        return <StudioCardDocumentation card={card} />;
    }
    const links = getCardLinks(card, activeProjectId);
    const projectId = card.project_id ?? activeProjectId;
    const inlineCamera = card.type === 'camera' ? buildInlineStreamedCamera(card) : null;
    const canPreviewConfigured =
        card.type === 'camera' && Boolean(projectId && card.id) && card.driver !== 'simulation';
    const canPreview = canPreviewConfigured || inlineCamera !== null;

    return (
        <div className={clsx(classes.card, ACCENT_CLASS[card.type])} data-testid={`studio-card-${card.type}`}>
            <div className={classes.topRow}>
                <div className={classes.badges}>
                    <span className={classes.typeBadge}>{card.type}</span>
                    {card.status ? (
                        <span className={clsx(classes.statusBadge, getStatusClass(card.status))}>{card.status}</span>
                    ) : null}
                </div>
            </div>

            <div className={classes.title}>{card.name}</div>
            {card.subtitle ? <div className={classes.subtitle}>{card.subtitle}</div> : null}

            {card.details ? (
                <div className={classes.metaRow}>
                    {Object.entries(card.details).map(([key, value]) =>
                        value !== null && value !== undefined ? (
                            <span key={key} className={classes.metaChip}>
                                {key}: {String(value)}
                            </span>
                        ) : null
                    )}
                </div>
            ) : null}

            {showPreview && canPreview ? (
                canPreviewConfigured && projectId && card.id ? (
                    <ConfiguredCameraPreview projectId={projectId} cameraId={card.id} />
                ) : inlineCamera ? (
                    <div className={classes.previewFrame}>
                        <WebsocketCamera camera={inlineCamera} />
                    </div>
                ) : null
            ) : null}

            {links.length > 0 || canPreview ? (
                <div className={classes.actions}>
                    {links.map((link) => (
                        <Link key={link.label} to={link.to} className={classes.actionLink}>
                            {link.label}
                        </Link>
                    ))}
                    {canPreview ? (
                        <button
                            type='button'
                            className={classes.actionButton}
                            onClick={() => setShowPreview((prev) => !prev)}
                        >
                            {showPreview ? 'Stop preview' : 'Preview'}
                        </button>
                    ) : null}
                </div>
            ) : null}
        </div>
    );
};

export const AgentStudioCardBlock = ({ raw }: { raw: string }) => {
    const { project_id } = useOptionalProjectId();

    let parsed: unknown;
    try {
        parsed = JSON.parse(raw);
    } catch {
        return <div className={classes.placeholder}>Loading card…</div>;
    }

    const rawItems = Array.isArray(parsed) ? parsed : [parsed];
    const cards = rawItems.map(normalizeCard).filter((item): item is StudioCardData => item !== null);

    if (cards.length === 0) {
        return null;
    }

    return (
        <div className={classes.stack}>
            {cards.map((card, idx) => (
                <SingleStudioCard
                    key={`${card.type}-${card.id ?? card.name}-${idx}`}
                    card={card}
                    activeProjectId={project_id}
                />
            ))}
        </div>
    );
};
