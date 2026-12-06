import io
import json
import numpy as np
from ._bridge_ctx import get_bridge, get_project_id


class InferenceResult:
    def __init__(self, payload):
        self.raw = payload
        self.run_id = payload["run_id"]
        self.model_id = payload["model_id"]
        self.model_name = payload["model_name"]
        self.method_name = payload["method_name"]
        self.requested_backend = payload["requested_backend"]
        self.actual_backend = payload["actual_backend"]
        self.cpu_fallback = payload["cpu_fallback"]
        self.latency_ms = payload["latency_ms"]
        self.outputs = {}
        self.output_list = []
        bridge = get_bridge()
        for out in payload.get("outputs", []):
            key = out.get("name", f"output_{out['index']}")
            if out.get("kind") == "tensor" and out.get("tensor_id"):
                npy_bytes = bytes(bridge.loadTensorAsNpy(out["tensor_id"]))
                arr = np.load(io.BytesIO(npy_bytes), allow_pickle=False)
                self.outputs[key] = arr
                self.output_list.append(arr)
            else:
                val = out.get("scalar_value")
                self.outputs[key] = val
                self.output_list.append(val)

    def summary(self):
        shapes = {
            k: (list(v.shape), str(v.dtype)) if hasattr(v, "shape") else type(v).__name__
            for k, v in self.outputs.items()
        }
        return {
            "run_id": self.run_id,
            "model": self.model_name,
            "method": self.method_name,
            "actual_backend": self.actual_backend,
            "cpu_fallback": self.cpu_fallback,
            "latency_ms": self.latency_ms,
            "outputs": shapes,
        }


def run(model_id_or_name, inputs, method="forward", backend="auto"):
    bridge = get_bridge()
    meta = json.loads(bridge.inspectModel(str(model_id_or_name)))
    pid = meta.get("project_id") or get_project_id()
    if isinstance(inputs, dict):
        items = list(inputs.items())
    elif isinstance(inputs, (list, tuple)):
        items = [(f"input_{i}", val) for i, val in enumerate(inputs)]
    else:
        items = [("input_0", inputs)]

    spec_list = []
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
        bridge.runInference(meta["id"], str(method), str(backend), json.dumps(spec_list))
    )
    return InferenceResult(payload)
