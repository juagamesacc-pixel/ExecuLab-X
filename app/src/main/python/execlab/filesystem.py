import json
from ._bridge_ctx import get_bridge, get_project_id


def list(path="", project_id=None):
    pid = project_id or get_project_id()
    return json.loads(get_bridge().listDirectory(pid, path))


def read(path, project_id=None):
    pid = project_id or get_project_id()
    return get_bridge().readFile(pid, path)


def write(path, content, project_id=None):
    pid = project_id or get_project_id()
    return json.loads(get_bridge().writeFile(pid, path, content))


def mkdir(path, project_id=None):
    pid = project_id or get_project_id()
    return json.loads(get_bridge().createDirectory(pid, path))


def rename(from_path, to_path, project_id=None):
    pid = project_id or get_project_id()
    return json.loads(get_bridge().renamePath(pid, from_path, to_path))


def move(from_path, to_path, project_id=None):
    pid = project_id or get_project_id()
    return json.loads(get_bridge().movePath(pid, from_path, to_path))


def delete(path, project_id=None):
    pid = project_id or get_project_id()
    return get_bridge().deletePath(pid, path)


def search(query, project_id=None):
    pid = project_id or get_project_id()
    return json.loads(get_bridge().searchWorkspace(pid, query))
