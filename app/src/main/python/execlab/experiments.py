import json
import time
from ._bridge_ctx import get_bridge, get_project_id


def save(
    name,
    result=None,
    notes="",
    metrics=None,
    project_id=None,
    model_id=None,
    dataset_id=None,
    script_path=None,
    parameters=None,
    logs="",
    latency_ms=0.0,
):
    pid = project_id or get_project_id()
    if result is not None and hasattr(result, "raw"):
        r = result.raw
        return json.loads(
            get_bridge().saveExperimentFromResult(
                pid,
                str(name),
                r["model_id"],
                r["method_name"],
                r["requested_backend"],
                r["actual_backend"],
                float(r["latency_ms"]),
                json.dumps(r.get("outputs", [])),
                json.dumps(metrics or {}),
                str(notes),
            )
        )
    if any(x is not None for x in (model_id, dataset_id, script_path, parameters)) or logs or latency_ms:
        return json.loads(
            get_bridge().saveExperimentDetailed(
                pid,
                str(name),
                str(model_id or ""),
                str(dataset_id or ""),
                str(script_path or ""),
                json.dumps(parameters or {}),
                json.dumps(metrics or {}),
                str(logs or ""),
                str(notes),
                float(latency_ms),
            )
        )
    return json.loads(
        get_bridge().createExperiment(pid, str(name), json.dumps(metrics or {}), str(notes))
    )


def run(name, fn, parameters=None, model_id=None, dataset_id=None, notes="", project_id=None):
    """Execute a Python callable `fn(params)` under tracked timing/logging and record the experiment."""
    params = parameters or {}
    t0 = time.perf_counter()
    out_metrics = fn(params) or {}
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if not isinstance(out_metrics, dict):
        out_metrics = {"result": out_metrics}
    return save(
        name=name,
        metrics=out_metrics,
        notes=notes,
        project_id=project_id,
        model_id=model_id,
        dataset_id=dataset_id,
        parameters=params,
        latency_ms=dt_ms,
        logs=f"Executed Python experiment '{name}' in {dt_ms:.2f} ms",
    )


def list():
    return json.loads(get_bridge().listExperiments())


def get(experiment_id):
    return json.loads(get_bridge().getExperiment(str(experiment_id)))


def compare(exp_a_id, exp_b_id):
    return json.loads(get_bridge().compareExperiments(str(exp_a_id), str(exp_b_id)))
