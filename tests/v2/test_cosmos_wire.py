"""The local worker protocol must not depend on NumPy private module paths."""
import io
import os
import pickle

import numpy as np
import pytest

from qi.interfaces import PipelineOutput
from qi.pipelines.cosmos import _WirePickler, send, receive


@pytest.mark.parametrize('value', [
    np.arange(12,dtype=np.float32).reshape(3,4)[:,::2],
    np.zeros((0,3),dtype=np.uint8), np.array(3,dtype=np.int64),
    np.float32(.125), np.int64(7), np.array([True,False]),
    np.array([(1,2.)],dtype=[('index','<i4'),('weight','<f4')]),
])
def test_wire_roundtrip_without_private_numpy_pickle_paths(value):
    buffer = io.BytesIO()
    _WirePickler(buffer, protocol=5).dump(PipelineOutput(value))
    data=buffer.getvalue()
    assert b'numpy._core' not in data and b'numpy.core' not in data
    output=pickle.loads(data).actions
    assert type(output) is type(value)
    assert output.dtype==value.dtype and output.shape==value.shape
    np.testing.assert_array_equal(output,value)


def test_framed_protocol_roundtrip():
    reader,writer=os.pipe()
    with os.fdopen(reader,'rb',buffering=0) as incoming, os.fdopen(writer,'wb',buffering=0) as outgoing:
        send(outgoing, (True, PipelineOutput(np.ones((2,8),np.float32))))
        ok,result=receive(incoming,timeout=2)
        assert ok
        np.testing.assert_array_equal(result.actions,np.ones((2,8),np.float32))


def test_wire_rejects_object_arrays():
    with pytest.raises(TypeError,match='Object arrays'):
        send(io.BytesIO(),np.array([object()],dtype=object))
