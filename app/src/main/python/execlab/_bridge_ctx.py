import threading

_local = threading.local()
_global_bridge = None
_global_project_id = None
_global_project_root = None


def set_context(bridge, project_id, project_root):
    global _global_bridge, _global_project_id, _global_project_root
    _local.bridge = bridge
    _local.project_id = project_id
    _local.project_root = project_root
    _global_bridge = bridge
    _global_project_id = project_id
    _global_project_root = project_root


def get_bridge():
    b = getattr(_local, "bridge", None) or _global_bridge
    if b is None:
        raise RuntimeError("ExecuLab Python bridge is not initialized for this execution context.")
    return b


def get_project_id():
    return getattr(_local, "project_id", None) or _global_project_id


def get_project_root():
    return getattr(_local, "project_root", None) or _global_project_root
