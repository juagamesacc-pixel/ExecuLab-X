import io
import json
import numpy as np
from ._bridge_ctx import get_bridge, get_project_id
from .inference import InferenceResult


class ModelHandle:
    def __init__(self, meta):
        self.meta = meta
        self.id = meta["id"]
        self.name = meta["name"]

    def methods(self):
        return json.loads(get_bridge().getModelMethods(self.id))

    def run(self, inputs, method="forward", backend="auto"):
        bridge = get_bridge()
        pid = self.meta.get("project_id") or get_project_id()
        spec_list = []
        if isinstance(inputs, dict):
            items = list(inputs.items())
        elif isinstance(inputs, (list, tuple)):
            items = [(f"input_{i}", val) for i, val in enumerate(inputs)]
        else:
            items = [("input_0", inputs)]

        for name, val in items:
            if val is None:
                spec_list.append({"name": str(name), "kind": "none"})
            elif isinstance(val, bool):
                spec_list.append({"name": str(name), "kind": "bool", "value": val})
            elif isinstance(val, int):
                spec_list.append({"name": str(name), "kind": "int", "value": val})
            elif isinstance(val, float):
                spec_list.append({"name": str(name), "kind": "double", "value": val})
            elif isinstance(val, str):
                spec_list.append({"name": str(name), "kind": "string", "value": val})
            else:
                arr = np.asarray(val)
                buf = io.BytesIO()
                np.save(buf, arr, allow_pickle=False)
                t_info = json.loads(bridge.saveTensorFromNpy(pid, f"py_in_{name}", buf.getvalue()))
                spec_list.append({
                    "name": str(name),
                    "kind": "tensor",
                    "tensor_id": t_info["id"],
                })

        payload = json.loads(
            bridge.runInference(self.id, str(method), str(backend), json.dumps(spec_list))
        )
        return InferenceResult(payload)


def list():
    return json.loads(get_bridge().listModels())


def inspect(model_id_or_name):
    return json.loads(get_bridge().inspectModel(str(model_id_or_name)))


def validate(model_id_or_name):
    return json.loads(get_bridge().validateModel(str(model_id_or_name)))


def load(model_id_or_name):
    meta = json.loads(get_bridge().loadModel(str(model_id_or_name)))
    return ModelHandle(meta)


def unload(model_id_or_name):
    return json.loads(get_bridge().unloadModel(str(model_id_or_name)))
