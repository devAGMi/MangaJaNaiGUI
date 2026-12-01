#!/usr/bin/env python3
"""Register one validated, local ZLUDA bootstrap install in the XDG menu."""
import argparse
import os
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("prefix", type=Path)
p.add_argument("--remove", action="store_true", help="remove this install's menu entry only")
a = p.parse_args()
prefix = a.prefix.resolve(strict=True)
launch = prefix / "launch.sh"
if not launch.is_file() or not os.access(launch, os.X_OK):
    p.error("expected executable launch.sh in a completed bootstrap directory")
if not (prefix / "inference" / "libaji_zluda.so").is_file():
    p.error("expected libaji_zluda.so in bootstrap directory")
# Desktop Entry Exec has two escaping layers: value escaping and argument
# quoting. Reject unusual control characters; escape literal percent codes.
def exec_arg(value: str) -> str:
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        p.error("control characters are not supported in install paths")
    value = value.replace("%", "%%")
    value = "".join("\\" + ch if ch in '\\\"$' + chr(96) else ch for ch in value)
    return ('"' + value + '"').replace("\\", "\\\\")
data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
if not data.is_absolute():
    p.error("XDG_DATA_HOME must be absolute")
apps = data / "applications"
import hashlib
key = hashlib.sha256(os.fsencode(prefix)).hexdigest()[:12]
entry = apps / f"mangajanai-zluda-{key}.desktop"
if a.remove:
    entry.unlink(missing_ok=True)
    print(f"Removed menu entry: {entry}")
else:
    apps.mkdir(parents=True, exist_ok=True)
    contents = (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=MangaJaNai GUI (ZLUDA experimental)\n"
        "Comment=Upscale manga and illustrations using AMD ZLUDA\n"
        f"Exec={exec_arg(str(launch))}\n"
        "Icon=applications-graphics\n"
        "Terminal=false\n"
        "Categories=Graphics;\n"
        "StartupNotify=true\n"
    )
    # Never overwrite a symlink or a pre-existing unrelated file.
    if entry.is_symlink():
        p.error("refusing to overwrite a symbolic link")
    try:
        with entry.open("x", encoding="utf-8") as out:
            out.write(contents)
    except FileExistsError:
        if not entry.is_file() or entry.read_text(encoding="utf-8") != contents:
            p.error("different desktop entry already exists")
    print(f"Registered menu entry: {entry}")
