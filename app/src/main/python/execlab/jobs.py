import json
from ._bridge_ctx import get_bridge


def list():
    return json.loads(get_bridge().listJobs())


def get(job_id):
    return json.loads(get_bridge().getJob(str(job_id)))


def cancel(job_id):
    return get_bridge().cancelJob(str(job_id))
