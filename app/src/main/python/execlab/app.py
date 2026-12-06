import json
from ._bridge_ctx import get_bridge

_PENDING_CHARTS = []


def status():
    return json.loads(get_bridge().getAppStatus())


def capabilities():
    return json.loads(get_bridge().getCapabilities())


def diagnostics():
    return json.loads(get_bridge().getDiagnostics())


def events(limit=25):
    return json.loads(get_bridge().getRecentEvents(int(limit)))


def plot(title, values, labels=None, kind="line"):
    """Records a numeric chart payload for live rendering in the Python IDE visualization pane."""
    vals = [float(v) for v in list(values)]
    lbls = [str(l) for l in list(labels)] if labels is not None else [str(i) for i in range(len(vals))]
    _PENDING_CHARTS.append({
        "title": str(title),
        "kind": str(kind),
        "values": vals[:256],
        "labels": lbls[:256],
    })


def chart(title, values, labels=None, kind="bar"):
    plot(title, values, labels=labels, kind=kind)


def consume_charts():
    global _PENDING_CHARTS
    out = list(_PENDING_CHARTS)
    _PENDING_CHARTS = []
    return out
