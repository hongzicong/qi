from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping
import numpy as np
from qi.specs import ActionSchema, InferenceRequest, Observation


@dataclass
class NamedAdapter:
    action_schema: ActionSchema
    camera_map: Mapping[str, str]
    state_key: str = 'state'
    prompt_key: str = 'prompt'
    observation_schema: str = 'named'

    def encode_observation(self, observation):
        return Observation(cameras={name: observation[key] for name,key in self.camera_map.items()},
            state=observation[self.state_key], prompt=str(observation.get(self.prompt_key, '')),
            timestamp=float(observation.get('timestamp', 0)),
            sequence_id=str(observation.get('sequence_id', 'default')),
            sequence=int(observation.get('sequence', 0)), schema=self.observation_schema)

    def decode_action(self, chunk):
        if chunk.schema != self.action_schema:
            raise ValueError('Checkpoint action semantics do not match the environment')
        return chunk.values.copy()


class PiperAdapter(NamedAdapter):
    """Dual Piper codec. ROS and motor commands remain in the action transport."""
    def __init__(self, action_schema, camera_map=None, **kwargs):
        if len(action_schema.names) != 14:
            raise ValueError('Dual Piper requires 14 explicitly named action dimensions')
        super().__init__(action_schema, camera_map or {
            'cam_high': 'cam_high', 'cam_left_wrist': 'cam_left_wrist',
            'cam_right_wrist': 'cam_right_wrist'}, observation_schema='piper_dual', **kwargs)


class LiberoAdapter(NamedAdapter):
    """LIBERO image orientation/resize must match the checkpoint preprocessing."""
    def __init__(self, action_schema, camera_map=None, **kwargs):
        if len(action_schema.names) != 7:
            raise ValueError('LIBERO requires a seven-dimensional action schema')
        if 'gripper' not in action_schema.names:
            raise ValueError('LIBERO requires an explicitly named gripper dimension')
        if action_schema.gripper not in {'open=1,closed=0', '-1=open,+1=closed'}:
            raise ValueError('Unsupported LIBERO gripper encoding')
        super().__init__(action_schema, camera_map or {'condition': 'condition'},
                         observation_schema='libero', **kwargs)

    def decode_action(self, chunk):
        action = super().decode_action(chunk)
        if self.action_schema.gripper == 'open=1,closed=0':
            index = self.action_schema.names.index('gripper')
            action[..., index] = 1.0 - 2.0 * action[..., index]
        return action


class RoboTwinAdapter(NamedAdapter):
    def __init__(self, action_schema, camera_map, **kwargs):
        super().__init__(action_schema, camera_map, observation_schema='robotwin', **kwargs)


class ReplaySource:
    def __init__(self, observations):
        self._iterator = iter(observations)

    def read(self):
        return next(self._iterator, None)


class RecordingSink:
    def __init__(self):
        self.actions = []
        self.stopped = False

    def write(self, action):
        if self.stopped:
            raise RuntimeError('Action sink is stopped')
        self.actions.append(np.array(action, copy=True))

    def stop(self):
        self.stopped = True


def run_loop(session, adapter, source, sink, *, sampler=None, seed=0):
    """Transport-neutral blocking loop, usable for replay, simulators and devices.

    The transport owns timing, safety and partial-chunk execution. The engine must
    already be prepared. No simulator import or robot motion occurs in this module.
    """
    try:
        while (raw := source.read()) is not None:
            request = InferenceRequest(adapter.encode_observation(raw), sampler=sampler or {}, seed=seed)
            result = session.infer(request)
            session.dispatch(result.actions, adapter, sink)
    finally:
        sink.stop()
