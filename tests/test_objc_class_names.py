"""Objective-C class names are global: two Python modules defining the same NSObject subclass name
crash the app at runtime ("X is overriding existing Objective-C class") when both are loaded."""
import re
from collections import defaultdict
from pathlib import Path

CLASS_RE = re.compile(r"^\s*class ([A-Za-z_]\w*)\((?:NS|WK|AV|objc\.)[\w.]*", re.M)


def test_objc_subclass_names_are_unique():
    seen = defaultdict(list)
    for path in (Path(__file__).resolve().parent.parent / "lippy").rglob("*.py"):
        for name in CLASS_RE.findall(path.read_text()):
            seen[name].append(path.name)
    dupes = {name: files for name, files in seen.items() if len(files) > 1}
    assert not dupes, f"Objective-C class names defined more than once: {dupes}"
