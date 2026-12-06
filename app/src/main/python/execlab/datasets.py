import json
from ._bridge_ctx import get_bridge, get_project_id


def list():
    return json.loads(get_bridge().listDatasets())


def create(name, headers, rows, project_id=None):
    pid = project_id or get_project_id()
    return json.loads(
        get_bridge().createCsvDataset(
            pid,
            str(name),
            json.dumps([str(h) for h in headers]),
            json.dumps([[str(c) for c in row] for row in rows]),
        )
    )


def import_file(relative_path, name=None, project_id=None):
    pid = project_id or get_project_id()
    return json.loads(get_bridge().importDataset(pid, str(relative_path), name or ""))


def read(dataset_id, offset=0, limit=100):
    return json.loads(get_bridge().previewDataset(str(dataset_id), int(offset), int(limit)))


def preview(dataset_id, offset=0, limit=25):
    return read(dataset_id, offset=offset, limit=limit)


def write(dataset_id, headers, rows):
    return json.loads(
        get_bridge().updateDatasetRows(
            str(dataset_id),
            json.dumps([str(h) for h in headers]),
            json.dumps([[str(c) for c in row] for row in rows]),
        )
    )


def transform(dataset_id, operation="shuffle", param=100):
    return json.loads(get_bridge().transformDataset(str(dataset_id), str(operation), int(param)))


def split(dataset_id, train_ratio=0.8, val_ratio=0.1):
    return json.loads(get_bridge().splitDataset(str(dataset_id), float(train_ratio), float(val_ratio)))


def export(dataset_id, relative_path):
    return get_bridge().exportDataset(str(dataset_id), str(relative_path))
