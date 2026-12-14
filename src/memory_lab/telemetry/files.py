import json
from hashlib import sha256


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source_digest():
    import evaluation
    import experiments
    import memory_lab
    from pathlib import Path

    hasher = sha256()
    for package in (memory_lab, evaluation, experiments):
        root = Path(package.__file__).parent
        hasher.update(package.__name__.encode())
        for path in sorted(root.rglob("*.py")):
            hasher.update(path.relative_to(root).as_posix().encode())
            hasher.update(path.read_bytes())
    return hasher.hexdigest()
