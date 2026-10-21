"""Configuration regressions, including explicit offline assets and action semantics."""
from dataclasses import replace
import numpy as np
import pytest
from qi import ActionSchema, InferenceRequest, Observation, PrecisionSpec, ReuseSpec, UnsupportedConfiguration
from qi.configuration import EngineConfig
from qi.pipelines.fastwam import FastWAMPlugin, FastWAMPipeline
from qi.pipelines.cosmos import CosmosPlugin
from qi.precision import validate_precision


def schema():
    return dict(names=['a'],units=['rad'],frame='joint',representation='absolute',
                gripper='none',interval_s=.02)


def test_config_resolves_paths_and_rejects_unknown_fields(tmp_path):
    raw=dict(model=dict(family='fastwam',variant='fastwam',checkpoint='weights.pt',
                        action_schema=schema(),norm_stats='stats.json',native_config='config.yaml',assets={'hf_cache':'hub'}))
    config=EngineConfig.from_mapping(raw,base_dir=tmp_path)
    assert config.model.checkpoint==str(tmp_path/'weights.pt')
    assert config.model.assets['hf_cache']==str(tmp_path/'hub')
    with pytest.raises(ValueError): EngineConfig.from_mapping({**raw,'silent_fallback':True})


def test_fastwam_context_has_no_conflicting_prompt():
    obs=Observation({'condition':np.zeros((8,8,3),np.uint8)},np.zeros(1),prompt='move',
                    context=np.zeros((8,16),np.float32),context_mask=np.ones(8,bool))
    native=FastWAMPlugin().preprocess(obs)
    assert native.prompt is None and native.context.shape==(8,16)
    with pytest.raises(UnsupportedConfiguration): CosmosPlugin().preprocess(obs)


def test_sparse_rejects_nonpreset_sampler_before_inference():
    pipeline=FastWAMPipeline.__new__(FastWAMPipeline)
    pipeline.reuse=ReuseSpec('sparse_wam')
    request=InferenceRequest(Observation({'condition':np.zeros((8,8,3),np.uint8)},np.zeros(1)),
                             sampler={'sigma_shift':2.})
    with pytest.raises(UnsupportedConfiguration,match='sigma_shift'):
        pipeline._request(request)


def test_quantized_sparse_uses_module_ffn_and_rejects_mixed_unknown_regions():
    validate_precision(PrecisionSpec('int4'),reuse=ReuseSpec('sparse_wam'),model_family='fastwam')
    with pytest.raises(UnsupportedConfiguration):
        validate_precision(PrecisionSpec('int8',overrides={'*.ffn.*':'fp8'}),reuse=ReuseSpec(),model_family='fastwam')


def test_libero_converts_native_gripper_without_mutating_model_result():
    from qi import ActionChunk
    from qi.environments import LiberoAdapter
    native = ActionSchema(('x','y','z','rx','ry','rz','gripper'),
                         ('controller_unit',)*6+('fraction',), 'libero_controller',
                         'mixed', 'open=1,closed=0', .05)
    values = np.zeros((3,7), np.float32)
    values[:,-1] = [0., .5, 1.]
    chunk = ActionChunk(values, native, 0, 'episode', 0)
    commands = LiberoAdapter(native).decode_action(chunk)
    np.testing.assert_array_equal(commands[:,-1], [1.,0.,-1.])
    np.testing.assert_array_equal(chunk.values[:,-1], [0.,.5,1.])
    signed = replace(native, gripper='-1=open,+1=closed')
    signed_chunk = ActionChunk(commands, signed, 0, 'episode', 0)
    np.testing.assert_array_equal(LiberoAdapter(signed).decode_action(signed_chunk), commands)
