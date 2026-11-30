"""A tiny stand-in for build123d used by the sandbox tests: Box(x, y, z) and export_stl (ASCII STL box, mm)."""

__all__ = ["Box", "export_stl"]


class Box:
    def __init__(self, x, y, z):
        self.size = (float(x), float(y), float(z))


def export_stl(shape, path):
    x, y, z = (s / 2 for s in shape.size)
    v = [(sx * x, sy * y, sz * z) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    lines = ["solid box"]
    for a, b, c, d in quads:
        for tri in ((a, b, c), (a, c, d)):
            lines.append("facet normal 0 0 0\n outer loop")
            lines += [" vertex %f %f %f" % v[i] for i in tri]
            lines.append(" endloop\nendfacet")
    lines.append("endsolid box")
    with open(path, "w") as handle:
        handle.write("\n".join(lines))
