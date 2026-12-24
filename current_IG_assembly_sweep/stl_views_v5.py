"""从仿真所用的 STL 三角面直接绘制孔板、九件夹持物和配合截面。"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFilter, ImageFont


PAPER = '#f5f7f9'
INK = '#172f42'
MUTED = '#50697b'
LINE = '#d5dfe6'
BOARD = '#91adbf'
SINGLE = '#28847e'
MULTIPLE = '#c86933'
PANEL_VIEW = 'stl_panel.png'
TOOLS_VIEW = 'stl_pegs.png'
FIT_VIEW = 'stl_fit.png'
OVERVIEW = 'stl_overview.png'


def color_for(target):
    return MULTIPLE if len(target['holes']) > 1 else SINGLE


@lru_cache(maxsize=48)
def font(size, bold=False):
    families = ('msyhbd.ttc', 'Dengb.ttf') if bold else ('msyh.ttc', 'Deng.ttf')
    for family in families:
        location = Path('C:/Windows/Fonts') / family
        if location.exists():
            return ImageFont.truetype(str(location), size=size)
    from matplotlib import font_manager
    filename = font_manager.findfont(font_manager.FontProperties(
        family=['Noto Sans CJK SC', 'Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
        weight='bold' if bold else 'regular'))
    return ImageFont.truetype(filename, size=size)


def label(draw, xy, text, size, fill=INK, bold=False, anchor='lm'):
    draw.text(xy, text, fill=fill, font=font(size, bold), anchor=anchor)


def _screen_basis(azimuth, elevation):
    direction, slope = np.deg2rad([azimuth, elevation])
    right = np.array([np.cos(direction), np.sin(direction), 0.])
    camera = np.array([np.sin(direction) * np.cos(slope), -np.cos(direction) * np.cos(slope),
                       np.sin(slope)])
    return np.array([right, np.cross(right, camera), camera]).T


def _rasterize(depth_buffer, image, points, colors):
    """逐三角形比较像素深度，避免孔口或相邻实体互相遮盖错误。"""
    height, width = depth_buffer.shape
    for triangle, color in zip(points, colors):
        left, top = np.maximum(0, np.ceil(triangle[:, :2].min(axis=0))).astype(int)
        right, bottom = np.minimum([width - 1, height - 1], np.floor(triangle[:, :2].max(axis=0))).astype(int)
        if right < left or bottom < top:
            continue
        first, second, third = triangle
        edge1, edge2 = second - first, third - first
        denominator = edge1[0] * edge2[1] - edge1[1] * edge2[0]
        if abs(denominator) < 1.e-12:
            continue
        offset_x = np.arange(left, right + 1)[None] - first[0]
        offset_y = np.arange(top, bottom + 1)[:, None] - first[1]
        weight1 = (offset_x * edge2[1] - offset_y * edge2[0]) / denominator
        weight2 = (edge1[0] * offset_y - edge1[1] * offset_x) / denominator
        depth = first[2] + weight1 * edge1[2] + weight2 * edge2[2]
        fragment = depth_buffer[top:bottom + 1, left:right + 1]
        mask = ((weight1 >= -1.e-8) & (weight2 >= -1.e-8) & (weight1 + weight2 <= 1. + 1.e-8)
                & (depth > fragment))
        fragment[mask] = depth[mask]
        image[top:bottom + 1, left:right + 1][mask] = color


def mesh_view(objects, size, azimuth=22., elevation=39., scale=None, magnification=2, focus=None):
    """正投影，输入为 (完整三角网格, 颜色) 序列。"""
    width, height = np.asarray(size) * magnification
    basis = _screen_basis(azimuth, elevation)
    surfaces = [(triangles @ basis, color) for triangles, color in objects]
    all_points = np.concatenate([points.reshape(-1, 3) for points, _ in surfaces])
    center = (all_points.min(axis=0) + all_points.max(axis=0)) / 2. if focus is None else np.asarray(focus) @ basis
    if scale is None:
        scale = .95 * np.min(np.asarray(size) / np.ptp(all_points[:, :2], axis=0))
    z_buffer = np.full((height, width), -np.inf, float)
    pixels = np.zeros((height, width, 3), np.uint8)
    for projected, color in surfaces:
        normal = np.cross(projected[:, 1] - projected[:, 0], projected[:, 2] - projected[:, 0])
        normal = -normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.e-15)
        facing = normal[:, 2] > 1.e-10
        normal = normal[facing]
        lamp = np.array([-.47, -.75, .46])
        illumination = .55 + .50 * np.maximum(0., normal @ lamp)
        highlight = np.maximum(0., normal @ np.array([-.27, -.44, .855])) ** 14
        colors = np.array(ImageColor.getrgb(color))[None] * illumination[:, None] + 24. * highlight[:, None]
        triangles = (projected[facing] - center) * (scale * magnification)
        triangles[:, :, :2] += [width / 2., height / 2.]
        _rasterize(z_buffer, pixels, triangles, np.clip(colors, 0., 255.).astype(np.uint8))
    alpha = (np.isfinite(z_buffer) * 255).astype(np.uint8)
    view = Image.fromarray(np.dstack((pixels, alpha)), 'RGBA')
    return view.resize(tuple(size), Image.Resampling.LANCZOS if hasattr(Image, 'Resampling') else Image.LANCZOS)


def place_mesh(page, view, position):
    shadow = view.getchannel('A').filter(ImageFilter.GaussianBlur(10)).point(lambda value: value * .13)
    page.paste(INK, (position[0] + 5, position[1] + 10, position[0] + 5 + view.width,
                    position[1] + 10 + view.height), shadow)
    page.paste(view, position, view.getchannel('A'))


def _sheet(title, subtitle, size):
    page = Image.new('RGB', size, PAPER)
    draw = ImageDraw.Draw(page)
    label(draw, (78, 82), title, 52, bold=True)
    label(draw, (80, 153), subtitle, 29, MUTED)
    draw.line((80, 208, size[0] - 80, 208), fill=LINE, width=2)
    return page, draw


def _polygon(draw, loop, origin, scale, fill, stroke=None, width=2):
    coords = loop * np.array([scale, -scale]) + origin
    points = [tuple(point) for point in coords]
    draw.polygon(points, fill=fill)
    if stroke:
        draw.line(points + points[:1], fill=stroke, width=width, joint='curve')


def _plan(draw, targets, board, origin, extent, fit):
    scale = extent / max(board['width'], board['height'])
    origin = np.asarray(origin)
    _polygon(draw, board['outline'], origin, scale, '#cddbe3' if fit else '#bed1dc', '#8faaba')
    for target in targets:
        anchor = origin + target['board_center'] * [scale, -scale]
        for hole in target['holes']:
            _polygon(draw, hole, anchor, scale, 'white', '#405e72')
        if fit:
            for tip in target['tips']:
                _polygon(draw, tip, anchor, scale, color_for(target))
        outline = np.vstack(target['holes'])
        text_anchor = anchor + [0, -outline[:, 1].max() * scale - 22]
        label(draw, tuple(text_anchor), '{:02d}'.format(target['kind'] + 1), 25, INK, True, 'mm')


def _panel(targets, board, output):
    page, draw = _sheet('装配面板   /   peg_board.stl',
                        '面板 230 × 230 × 50 mm     ·     13 个通孔     ·     9 个装配目标', (2380, 1430))
    label(draw, (80, 284), '面板立体图', 36, bold=True)
    label(draw, (1310, 284), '装配面俯视图', 36, bold=True)
    view = mesh_view([(board['triangles'], BOARD)], (1190, 970), azimuth=22., elevation=51.)
    place_mesh(page, view, (60, 365))
    _plan(draw, targets, board, (1298, 1324), 990, False)
    label(draw, (80, 1372), '网格保留板边圆角及通孔内壁。右图编号与夹持件、配合截面图一一对应。', 26, MUTED)
    page.save(output / PANEL_VIEW)


def _tools(targets, peg, output):
    page, draw = _sheet('九件夹持物   /   peg.stl',
                        '立体图按源文件的轴尖朝向绘制，右侧截面按插入面板时的朝向绘制。九件总长均为 100 mm。',
                        (2310, 2010))
    surfaces = [target['tool'] * target['flip'] for target in targets]
    basis = _screen_basis(24., 31.)
    spans = np.array([np.ptp((body @ basis).reshape(-1, 3), axis=0)[:2] for body in surfaces])
    scale = .95 * np.min([350. / spans[:, 0].max(), 435. / spans[:, 1].max()])
    for target, triangles in zip(targets, surfaces):
        number = target['kind']
        row, column = divmod(number, 3)
        left, top = 72 + column * 730, 255 + row * 562
        draw.rounded_rectangle((left, top, left + 706, top + 539), radius=14, fill='white', outline=LINE, width=2)
        color = color_for(target)
        label(draw, (left + 35, top + 52), '{:02d}'.format(number + 1), 35, color, True)
        label(draw, (left + 113, top + 52), target['name'], 34, INK, True)
        view = mesh_view([(triangles, color)], (350, 435), 24., 31., scale)
        place_mesh(page, view, (left + 20, top + 84))
        tips = np.vstack(target['tips'])
        center = (tips.min(axis=0) + tips.max(axis=0)) * .5
        for tip in target['tips']:
            _polygon(draw, tip - center, (left + 525, top + 244), 4.25, color)
        label(draw, (left + 525, top + 414), '插入端截面', 24, MUTED, anchor='mm')
        if len(target['holes']) > 1:
            detail = '{} 轴  ·  轴段 {:.0f} mm'.format(len(target['holes']), target['depth'])
        else:
            detail = '单轴  ·  等截面'
        label(draw, (left + 525, top + 462), detail, 24, INK, True, 'mm')
    label(draw, (80, 1954), '青色为单轴件，橙色为多轴件。每件夹持物独立显示，保留原始连接座与轴间距。', 26, MUTED)
    label(draw, (2230, 1954), '{:,} 个三角面'.format(peg['triangle_count']), 26, MUTED, anchor='rm')
    page.save(output / TOOLS_VIEW)


def _fit(targets, board, output):
    page, draw = _sheet('轴孔配合核对', '左图为装配面的名义对中位置。白色区域为孔缘与插入端之间的间隙。', (2240, 1460))
    _plan(draw, targets, board, (74, 1372), 1130, True)
    left = 1280
    for column, title in zip((left, 1390, 1720, 1940), ('编号', '夹持物', '配合孔数', '端面间隙')):
        label(draw, (column, 290), title, 28, MUTED, True)
    draw.line((left, 338, 2160, 338), fill=LINE, width=3)
    for target in targets:
        number = target['kind']
        vertical = 388 + 91 * number
        label(draw, (left, vertical), '{:02d}'.format(number + 1), 31, color_for(target), True)
        label(draw, (1390, vertical), target['name'], 30, INK)
        label(draw, (1775, vertical), str(len(target['holes'])), 31, anchor='mm')
        label(draw, (1940, vertical), '{:.3f} mm'.format(min(target['gaps'])), 30)
        draw.line((left, vertical + 45, 2160, vertical + 45), fill=LINE, width=2)
    label(draw, (left, 1250), '间隙按两条 STL 端面轮廓间的最短距离计算。', 26, MUTED)
    label(draw, (left, 1306), '多轴件取各轴间隙的最小值。', 26, MUTED)
    page.save(output / FIT_VIEW)


def _overview(targets, board, output):
    page, draw = _sheet('夹持件原始摆放与装配姿态',
                        '左图还原 peg.stl 的九个实体。右图将每件刚性翻转后，按对应孔位显示名义插入姿态。',
                        (2400, 1460))
    label(draw, (80, 287), '夹持件原始摆放', 36, bold=True)
    label(draw, (1250, 287), '装配几何预览', 36, bold=True)
    original, aligned = [], [(board['triangles'], BOARD)]
    for target in targets:
        local = target['tool'] - np.r_[target['offset'], 0.]
        source = local * target['flip'] + target['source_origin']
        original.append((source, color_for(target)))
        position = np.r_[target['board_center'], -target['depth']]
        aligned.append((target['tool'] + position, color_for(target)))
    for left, objects in ((52, original), (1220, aligned)):
        view = mesh_view(objects, (1120, 975), azimuth=18., elevation=48.)
        place_mesh(page, view, (left, 352))
    label(draw, (80, 1380), '青色为 6 件单轴件，橙色为 2 件双轴件和 1 件三轴件。', 26, MUTED)
    label(draw, (1250, 1380), '三轴件插入 60 mm，伸出板底 10 mm。其余各件插入 50 mm。', 26, MUTED)
    page.save(output / OVERVIEW)


def write_previews(targets, peg, board, output):
    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    _panel(targets, board, output)
    _tools(targets, peg, output)
    _fit(targets, board, output)
    _overview(targets, board, output)
    return [output / name for name in (PANEL_VIEW, TOOLS_VIEW, FIT_VIEW, OVERVIEW)]
