// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from '@rstest/core';

import { SchemaAutopilotRecordingState } from '../../api/openapi-spec';
import { describeAutopilot } from './autopilot-status';

const recording: SchemaAutopilotRecordingState = {
    phase: 'stopped',
    message: '',
    saved: 0,
    discarded: 0,
    discards: {},
    max_episodes: 0,
};

describe('describeAutopilot', () => {
    it('says the autopilot is off while nothing records', () => {
        expect(describeAutopilot(null).variant).toBe('neutral');
        expect(describeAutopilot({ ...recording, phase: 'stopped' }).variant).toBe('neutral');
    });

    it('follows the episode phase of the recording', () => {
        expect(describeAutopilot({ ...recording, phase: 'preparing' }).text).toBe('laying out the next episode');
        expect(describeAutopilot({ ...recording, phase: 'saving' }).variant).toBe('positive');
    });
});
