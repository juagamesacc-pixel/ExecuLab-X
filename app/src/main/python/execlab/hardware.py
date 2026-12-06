import json
from ._bridge_ctx import get_bridge


def inspect():
    return json.loads(get_bridge().inspectHardware())


def backends():
    return json.loads(get_bridge().listBackends())


def benchmark(model_id, method="forward", backend="xnnpack", warmup=3, runs=15):
    return json.loads(
        get_bridge().benchmarkModel(str(model_id), str(method), str(backend), int(warmup), int(runs))
    )
