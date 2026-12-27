"""Collect the licence and notice files of every installed distribution.

Run it with the Python of the environment to inspect, not the SBOM tools'
Python:

    <runtime python> tools/collect_licence_texts.py <output.json>

It reads the files that each package ships in its own *.dist-info folder
whose name starts with LICENSE, LICENCE, COPYING or NOTICE. The output maps
a normalised package name to its version and those files with their text.
tools/notices.py --write turns that into the licence texts in
THIRD_PARTY_NOTICES.md.
"""
from __future__ import annotations

import json
import re
import sys
from importlib import metadata

_WANT = re.compile(r"^(LICEN[CS]E|COPYING|NOTICE)[^/]*$", re.IGNORECASE)


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def collect() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for dist in metadata.distributions():
        name = dist.metadata.get("Name")
        if not name:
            continue
        files = []
        for entry in dist.files or []:
            parts = str(entry).replace("\\", "/").split("/")
            if not parts[0].endswith(".dist-info") or not _WANT.match(parts[-1]):
                continue
            try:
                text = dist.read_text("/".join(parts[1:]))
            except (OSError, UnicodeError):
                text = None
            if text and text.strip():
                files.append({"path": "/".join(parts[1:]), "text": text.replace("\r\n", "\n")})
        out[norm(name)] = {"name": name, "version": dist.version or "",
                           "files": sorted(files, key=lambda f: f["path"])}
    return out


def main(argv=None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        print(__doc__)
        return 2
    with open(args[0], "w", encoding="utf-8") as fh:
        json.dump(collect(), fh, indent=1, sort_keys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
