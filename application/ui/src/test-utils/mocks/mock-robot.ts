import { HttpResponse } from 'msw';

import { SchemaSo101FollowerRobotOutput, SchemaSo101LeaderRobotOutput } from '../../api/openapi-spec';

/**
 * A robot response for a single-robot handler. ``openapi-msw`` cannot resolve the response union of
 * ``/api/projects/{project_id}/robots/{robot_id}`` (a discriminator ``anyOf``), so it types the handler
 * as returning only the error body: the response is cast, while the path and params stay checked.
 */
export const robotJsonResponse = (robot: object): never => HttpResponse.json(robot) as never;

export const getMockedFollowerRobot = (
    overrides: Partial<SchemaSo101FollowerRobotOutput> = {}
): SchemaSo101FollowerRobotOutput => ({
    id: 'robot-1',
    name: 'Workbench follower',
    type: 'SO101_Follower',
    payload: { connection_string: '/dev/ttyACM0', serial_number: '', unit: 'normalized' },
    ...overrides,
});

export const getMockedLeaderRobot = (
    overrides: Partial<SchemaSo101LeaderRobotOutput> = {}
): SchemaSo101LeaderRobotOutput => ({
    id: 'leader-1',
    name: 'Workbench leader',
    type: 'SO101_Leader',
    payload: { connection_string: '/dev/ttyACM1', serial_number: '', unit: 'normalized' },
    ...overrides,
});
