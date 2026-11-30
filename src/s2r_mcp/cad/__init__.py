"""Sandboxed CAD script runner: ``cad_object`` builds a library object from a build123d or CadQuery script.

Only ``cad_tool`` and ``runner`` are used by the server process, and neither imports a CAD library. The scripts
and the CAD libraries run in a child process (``child.py``).
"""
