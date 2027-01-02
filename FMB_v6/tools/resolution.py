"""Set contact-generation distance on the workpieces, stock tray and test stops.

The nominal rest offset stays at zero. All geometry, masses and friction remain
unchanged. This modifies only the collision model on the isolated physics side.
"""

GAP_MM = 0.006


def configure(mm=GAP_MM):
    from sim import scene

    if mm not in (GAP_MM, 0.025):
        raise ValueError("unsupported contact offset study")
    default = scene.collider

    def collider(x, mat=None, mode=None, gap=0.000025):
        path = str(x.GetPrim().GetPath())
        if (
            path.startswith(scene.PINS + "/")
            or path.startswith("/World/FMB_small/hidden_")
            or path in ("/World/FMB_small/resinBoard", "/World/stockTray")
        ):
            gap = mm * 0.001
        return default(x, mat, mode, gap)

    scene.collider = collider
