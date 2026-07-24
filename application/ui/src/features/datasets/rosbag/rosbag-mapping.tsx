import { Checkbox, Content, Flex, Heading, InlineAlert, Item, NumberField, Picker, Text, TextField } from '@geti-ui/ui';

import type { SchemaRosbagImportMapping, SchemaRosbagTopic } from '../../../api/openapi-spec';

const toStream = (topic: SchemaRosbagTopic, key: string) => ({
    id: topic.name,
    key,
    topic: topic.name,
    message_type: topic.message_type,
});

const splitTopics = (topics: SchemaRosbagTopic[]) => ({
    states: topics.filter((topic) => topic.mapping_role === 'state'),
    actions: topics.filter((topic) => topic.mapping_role === 'action'),
    cameras: topics.filter((topic) => topic.mapping_role === 'camera'),
});

const cameraKey = (index: number) => `observation.images.camera_${index + 1}`;

export const buildDefaultRosbagMapping = (topics: SchemaRosbagTopic[]): SchemaRosbagImportMapping | undefined => {
    const { states, actions, cameras } = splitTopics(topics);
    if (!states[0] || !actions[0]) {
        return undefined;
    }

    return {
        robot_type: '',
        fps: 15,
        streams: [
            toStream(states[0], 'observation.state'),
            toStream(actions[0], 'action'),
            ...cameras.map((camera, index) => toStream(camera, cameraKey(index))),
        ],
    };
};

interface RosbagMappingProps {
    topics: SchemaRosbagTopic[];
    mapping: SchemaRosbagImportMapping | undefined;
    onChange: (mapping: SchemaRosbagImportMapping) => void;
}

export const RosbagMapping = ({ topics, mapping, onChange }: RosbagMappingProps) => {
    if (!mapping) {
        return (
            <InlineAlert variant='negative'>
                <Content>No supported state and action topics are shared by all bags.</Content>
            </InlineAlert>
        );
    }

    const { states, actions, cameras } = splitTopics(topics);
    const state = mapping.streams.find((stream) => stream.key === 'observation.state');
    const actionOrder = mapping.streams.filter((stream) => stream.key === 'action').map((stream) => stream.topic);

    const selectState = (topicName: string) => {
        const topic = states.find(({ name }) => name === topicName);
        if (topic) {
            onChange({
                ...mapping,
                streams: mapping.streams.map((stream) =>
                    stream === state ? toStream(topic, 'observation.state') : stream
                ),
            });
        }
    };

    const toggleStream = (topic: SchemaRosbagTopic, key: string, selected: boolean) => {
        const remaining = mapping.streams.filter((stream) => stream.topic !== topic.name);
        onChange({ ...mapping, streams: selected ? [...remaining, toStream(topic, key)] : remaining });
    };

    return (
        <Flex direction='column' gap='size-150'>
            <Heading level={4}>ROS bag mapping</Heading>
            <Text>Only supported topics present in every bag can be selected.</Text>
            <Flex gap='size-100'>
                <TextField
                    width='100%'
                    label='Robot type'
                    value={mapping.robot_type ?? ''}
                    onChange={(robot_type) => onChange({ ...mapping, robot_type })}
                />
                <NumberField
                    width='100%'
                    label='Dataset FPS'
                    value={mapping.fps}
                    minValue={1}
                    maxValue={240}
                    onChange={(fps) => onChange({ ...mapping, fps })}
                />
            </Flex>
            <Picker
                label='Robot state'
                width='100%'
                items={states}
                selectedKey={state?.topic}
                onSelectionChange={(value) => value !== null && selectState(value.toString())}
            >
                {(topic) => <Item key={topic.name}>{topic.name}</Item>}
            </Picker>
            <Text>
                <strong>Training action sources</strong>
            </Text>
            {actions.map((topic) => (
                <Checkbox
                    key={topic.name}
                    isSelected={actionOrder.includes(topic.name)}
                    onChange={(selected) => toggleStream(topic, 'action', selected)}
                >
                    {topic.name}
                </Checkbox>
            ))}
            <Text>
                {actionOrder.length ? `Action order: ${actionOrder.join(', ')}` : 'Select at least one action source.'}
            </Text>
            {cameras.length > 0 && (
                <Text>
                    <strong>Cameras</strong>
                </Text>
            )}
            {cameras.map((topic, index) => (
                <Checkbox
                    key={topic.name}
                    isSelected={mapping.streams.some((stream) => stream.topic === topic.name)}
                    onChange={(selected) => toggleStream(topic, cameraKey(index), selected)}
                >
                    {topic.name}
                </Checkbox>
            ))}
        </Flex>
    );
};
