"""Coverage cell identities for the mixed stacking task."""


def stack_cell(mode, colors, roles, stack_order=()):
    if mode == "pair":
        order = [roles["target"], roles["base"]]
    elif mode == "tower":
        order = [roles[role] for role in ("bottom", "middle", "top")]
    elif mode == "all":
        if len(colors) == 2:
            return mode, 2, *sorted(colors.values())
        order = stack_order
    else:
        raise ValueError(f"Unknown stacking mode: {mode}")
    return mode, len(colors), *(colors[name] for name in order)


def sidecar_cell(row):
    return stack_cell(row["mode"], {name: obj["color"] for name, obj in row["objects"].items() if obj["active"]},
                      row["roles"], row.get("stack_order", ()))


def spec_cell(spec):
    return stack_cell(spec.mode, {name: obj.color for name, obj in spec.objects.items() if obj.active},
                      spec.roles, spec.goal.get("stack_order", ()))
