import json
from ._bridge_ctx import get_bridge, get_project_id


def recent(limit=30):
    return json.loads(get_bridge().getRecentEvents(int(limit)))


def emit(summary, project_id=None):
    pid = project_id or get_project_id()
    return json.loads(get_bridge().emitPythonEvent(pid, str(summary)))
