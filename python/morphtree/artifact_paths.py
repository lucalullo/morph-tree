"""Current facade file paths;does not change frozen standalone primitives."""
import os
from pathlib import Path

def local_artifact_path(path):
    """Preserve short/POSIX paths;use an absolute Windows long-path spelling.

    Both sides of the atomic rename need a usable OS path. This is lexical
    normalization only: no realpath lookup, parent creation or Windows policy
    change is performed. It does not change the caller's filesystem permissions.
    """
    result=Path(path)
    if os.name!='nt':return result
    absolute=os.path.abspath(result)
    if len(absolute)<260 or absolute.startswith('\\\\?\\'):return result
    return Path('\\\\?\\UNC\\'+absolute[2:]if absolute.startswith('\\\\')else'\\\\?\\'+absolute)
