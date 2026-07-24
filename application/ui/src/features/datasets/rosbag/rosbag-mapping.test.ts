import { describe, expect, it } from '@rstest/core';

import type { SchemaRosbagTopic } from '../../../api/openapi-spec';
import { buildDefaultRosbagMapping } from './rosbag-mapping';

const topics: SchemaRosbagTopic[] = [
    { name: '/joints', message_type: 'sensor_msgs/msg/JointState', mapping_role: 'state', message_count: 1 },
    { name: '/commands', message_type: 'geometry_msgs/msg/Twist', mapping_role: 'action', message_count: 1 },
    { name: '/left/camera', message_type: 'sensor_msgs/msg/CompressedImage', mapping_role: 'camera', message_count: 1 },
    {
        name: '/right/camera',
        message_type: 'sensor_msgs/msg/CompressedImage',
        mapping_role: 'camera',
        message_count: 1,
    },
    { name: '/odom', message_type: 'nav_msgs/msg/Odometry', message_count: 1 },
];

describe('buildDefaultRosbagMapping', () => {
    it('uses the advertised roles and gives cameras distinct output keys', () => {
        const mapping = buildDefaultRosbagMapping(topics);

        expect(mapping?.streams.map(({ topic, key }) => [topic, key])).toEqual([
            ['/joints', 'observation.state'],
            ['/commands', 'action'],
            ['/left/camera', 'observation.images.camera_1'],
            ['/right/camera', 'observation.images.camera_2'],
        ]);
    });

    it('requires both a state and an action topic', () => {
        expect(buildDefaultRosbagMapping(topics.filter((topic) => topic.mapping_role !== 'action'))).toBeUndefined();
    });
});
