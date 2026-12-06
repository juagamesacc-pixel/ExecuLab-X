import json
from ._bridge_ctx import get_bridge, get_project_id


def list():
    return json.loads(get_bridge().listProjects())


def current():
    return get_project_id()


def get(project_id=None):
    pid = project_id or get_project_id()
    return json.loads(get_bridge().getProject(pid))


def create(name, description=""):
    return json.loads(get_bridge().createProject(name, description))
