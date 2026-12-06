import io
import json
import numpy as np
from ._bridge_ctx import get_bridge, get_project_id


def save_array(name, array, project_id=None):
    pid = project_id or get_project_id()
    arr = np.asarray(array)
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return json.loads(get_bridge().saveTensorFromNpy(pid, str(name), buf.getvalue()))


def load_array(tensor_id):
    raw_bytes = bytes(get_bridge().loadTensorAsNpy(str(tensor_id)))
    buf = io.BytesIO(raw_bytes)
    return np.load(buf, allow_pickle=False)


def create(name, shape, dtype="float32", mode="zeros", seed=None, project_id=None):
    pid = project_id or get_project_id()
    return json.loads(
        get_bridge().createTensor(
            pid,
            str(name),
            json.dumps(list(shape)),
            str(dtype),
            str(mode),
            -1 if seed is None else int(seed),
        )
    )


def inspect(tensor_id):
    return json.loads(get_bridge().inspectTensor(str(tensor_id)))


def compare(tensor_a_id, tensor_b_id):
    return json.loads(get_bridge().compareTensors(str(tensor_a_id), str(tensor_b_id)))
