"""Shared renderer for interactive playback, video, and action keyframes."""
import numpy as np

COLORS = ['#3576dc', '#e25f40', '#9564cf', '#16998b',
          '#bf4888', '#968000', '#188db2', '#617634']
NAMES = ['圆柱', '圆锥', '五棱柱', '六棱柱', 'L 形柱', 'T 形柱', '矩形柱', '十字柱']
PHASES = {'descent': '下落接近 / 首次接触', 'rotation': '绕接触支点偏转 / 返回',
          'search': '贴板平移 / 孔口跟随', 'spiral': '装配螺旋 / 名义位姿',
          'keyframe': '本步结束 / 更新匹配与位姿', 'initial': '初始状态 / 尚无观测'}


def shape_faces(model, item):
    faces = []
    pose = np.asarray(item['pose'])
    for part in model.POLY_TEMPLATES[item['kind']]:
        vertices = model.transform(part['vertices'], pose)
        for indices in part['faces']:
            face = vertices[indices]
            if model.field(face.mean(axis=0)[None], item['kind'], pose)[0] < -.015:
                continue
            clipped = []
            sign = 1. if item['male'] else -1.
            for first, second in zip(face, np.roll(face, -1, axis=0)):
                inside_first, inside_second = sign * first[2] >= 0., sign * second[2] >= 0.
                if inside_first:
                    clipped.append(first)
                if inside_first != inside_second:
                    clipped.append(first + first[2] / (first[2] - second[2]) * (second - first))
            if len(clipped) >= 3:
                faces.append(np.asarray(clipped))
    return faces


class Presentation:
    def __init__(self, model, trace, width=1600, height=1000):
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
        self.plt, self.model, self.trace = plt, model, trace
        self.Poly, self.Line = Poly3DCollection, Line3DCollection
        available = {font.name for font in font_manager.fontManager.ttflist}
        font = next((name for name in ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC'] if name in available), 'DejaVu Sans')
        plt.rcParams.update({'font.family': font, 'axes.unicode_minus': False,
                             'text.color': '#24364a', 'axes.labelcolor': '#58677a',
                             'xtick.color': '#758395', 'ytick.color': '#758395'})
        self.figure = plt.figure(figsize=(width / 100., height / 100.), dpi=100, facecolor='#f5f7fb')
        self.figure.canvas.manager.set_window_title('Seed 0 | Assembly presentation')
        self.world = self.figure.add_axes([.012, .295, .64, .625], projection='3d')
        self.detail = self.figure.add_axes([.665, .555, .315, .345], projection='3d')
        self.axes = [self.world, self.detail]
        self.figure.text(.035, .96, '接触驱动的探索与装配', fontsize=24, weight='bold')
        self.figure.text(.035, .928, 'INFORMATION GAIN  /  SEED 0  /  120 × 80 mm', fontsize=10, color='#758395')
        self.counter = self.figure.text(.975, .963, '', ha='right', fontsize=20, weight='bold')
        self.metrics = self.figure.text(.975, .932, '', ha='right', fontsize=11)
        self.phase = self.figure.text(.045, .89, '', fontsize=13, weight='bold')
        self.tool_info = self.figure.text(.045, .864, '', fontsize=10, color='#95651a')
        self.figure.text(.68, .9, '接触局部 · 与主视图相同世界坐标', fontsize=12, weight='bold')
        self.pose_info = self.figure.text(.68, .541, '', fontsize=9)
        self.figure.text(.04, .286, '模板匹配与 6D 位姿估计', fontsize=13, weight='bold')
        for horizontal, label in zip([.04, .16, .34, .53], [
                '模板', '位置 x / y / z  [mm]', '旋转向量 rx / ry / rz  [°]', '状态 / 拟合 RMS']):
            self.figure.text(horizontal, .262, label, fontsize=9, color='#758395')
        self.rows = []
        for kind in range(8):
            ordinate = .237 - kind * .022
            self.figure.text(.04, ordinate, '●  ' + NAMES[kind], fontsize=10, color=COLORS[kind])
            self.rows.append([self.figure.text(horizontal, ordinate, '', fontsize=9)
                              for horizontal in [.16, .34, .53]])
        self.match_axis = self.figure.add_axes([.74, .196, .225, .26], facecolor='#f5f7fb')
        self.bars = self.match_axis.barh(np.arange(8), np.zeros(8), color=COLORS, height=.54)
        self.match_axis.set(yticks=np.arange(8), yticklabels=NAMES, xlim=(0., 1.05), xticks=[])
        self.match_axis.invert_yaxis()
        self.match_axis.tick_params(axis='both', length=0, labelsize=9)
        for spine in self.match_axis.spines.values():
            spine.set_visible(False)
        self.match_title = self.figure.text(.68, .494, '', fontsize=12, weight='bold')
        self.match_note = self.figure.text(.68, .474, '', fontsize=9, color='#758395')
        self.match_values = [self.match_axis.text(.02, kind, '', va='center', fontsize=8) for kind in range(8)]
        self.figure.text(.68, .155, '条长 = exp[−(候选分数 − 最小分数)]，非后验概率', fontsize=8, color='#758395')
        self.figure.text(.68, .129, '灰色：真值    彩色：当前估计    金色：夹持物体', fontsize=9)
        self.figure.text(.68, .105, '红色：最近接触    深色 / 彩色点：累计观测及关联', fontsize=9)
        self.figure.text(.04, .035, '每步保留状态关键帧；中间帧回放记录的运动。跨指令起点直接切换。', fontsize=9, color='#758395')
        self.figure.text(.975, .035, '几何接触模拟 · 装配螺旋为原算法的名义位姿检验', ha='right', fontsize=8, color='#758395')
        self.progress_axis = self.figure.add_axes([.035, .012, .94, .006])
        self.progress_axis.set(xlim=(0., len(trace['actions'])), ylim=(0., 1.))
        self.progress_axis.axis('off')
        self.progress_axis.axhspan(0, 1, color='#dce3ed')
        self.progress = self.progress_axis.barh(.5, 0., height=1., color='#267baf')[0]
        self.estimates, self.cached_state = [[], []], None
        self.tool_artists, self.clouds, self.new_clouds, self.trails, self.triads = [], [], [], [], []
        for axis in self.axes:
            axis.computed_zorder = False
            axis.set_facecolor('#f5f7fb')
            axis.set_proj_type('ortho')
            axis.view_init(elev=28, azim=-65)
            axis.set(xlabel='x / mm', ylabel='y / mm', zlabel='z / mm')
            axis.tick_params(labelsize=7, pad=0)
            for component in [axis.xaxis, axis.yaxis, axis.zaxis]:
                component.pane.fill = False
                component.pane.set_edgecolor('#e5eaf1')
                component._axinfo['grid']['color'] = (.83, .87, .92, .45)
            board = [[[0., 0., 0.], [120., 0., 0.], [120., 80., 0.], [0., 80., 0.]]]
            axis.add_collection3d(self.Poly(board, facecolors='#b8c5d3', edgecolors='#a8b7c7', alpha=.055, linewidths=.7))
            for site in trace['scene']:
                axis.add_collection3d(self.Poly(shape_faces(model, site), facecolors='#8794a2',
                                               edgecolors='#7d8a98', alpha=.16, linewidths=.35, zorder=2))
            self.tool_artists.append(axis.add_collection3d(self.Poly([], facecolors='#edb544',
                                                                    edgecolors='#91651d', alpha=.62, linewidths=.5, zorder=8)))
            self.clouds.append(axis.scatter([], [], [], s=9, depthshade=False, zorder=12))
            self.new_clouds.append(axis.scatter([], [], [], s=34, color='#ed4255',
                                                edgecolors='white', linewidths=.5, depthshade=False, zorder=14))
            self.trails.append(axis.plot([], [], [], color='#ca921e', linewidth=1.1, alpha=.8, zorder=9)[0])
            self.triads.append([axis.plot([], [], [], color=color, linewidth=1.8, zorder=10)[0]
                                for color in ['#e45f62', '#6fa555', '#467fe1']])
        self.world.set(xlim=(-5, 125), ylim=(-5, 85), zlim=(-20, 78))
        self.world.set_box_aspect((130, 90, 98))
        self.tool_cache = {}

    def update_state(self, state):
        if state is self.cached_state:
            return
        self.cached_state = state
        for axis_index, axis in enumerate(self.axes):
            for artist in self.estimates[axis_index]:
                artist.remove()
            self.estimates[axis_index] = []
            for estimate in state['estimates']:
                color = COLORS[estimate['kind']]
                artist = self.Poly(shape_faces(self.model, estimate), facecolors=color,
                                   edgecolors=color, linewidths=.55, alpha=.24, zorder=4)
                axis.add_collection3d(artist)
                self.estimates[axis_index].append(artist)
                center = np.asarray(estimate['pose'])[:3]
                matrix = self.model.rotation(np.asarray(estimate['pose'])[3:])
                segments = [[center, center + matrix[:, dimension] * 5.] for dimension in range(3)]
                axes_artist = self.Line(segments, colors=[color] * 3, linewidths=1.2, zorder=5)
                axis.add_collection3d(axes_artist)
                self.estimates[axis_index].append(axes_artist)
        for kind, row in enumerate(self.rows):
            estimate = next((item for item in state['estimates'] if item['kind'] == kind), None)
            if estimate is None:
                values = ['—', '—', '尚未匹配']
            else:
                pose = np.asarray(estimate['pose'])
                values = [' / '.join('{:.1f}'.format(value) for value in pose[:3]),
                          ' / '.join('{:.1f}'.format(value) for value in np.rad2deg(pose[3:]))]
                status = '已装配' if estimate.get('assembled') else ('已确认' if estimate.get('confirmed') else '估计中')
                rms = np.sqrt(max(0., estimate.get('surface_cost', 0.)))
                values.append('{} / {:.3f}'.format(status, rms))
            for artist, value in zip(row, values):
                artist.set_text(value)

    def draw(self, frame):
        state, action, segment = frame['state'], frame['action'], frame['segment']
        self.update_state(state)
        self.counter.set_text('STEP {:03d} / {:03d}'.format(frame['step'], len(self.trace['actions'])))
        self.metrics.set_text('定位 {}/8  ·  装配 {}/8  ·  接触 {}  ·  风险 {:.3f}'.format(
            state['located'], len(state['completed']), len(state['points']), state['uncertainty']['overall']))
        prefix = '探索' if action and action['mode'] != 'assembly' else '装配'
        phase = PHASES[frame['phase']]
        if frame['phase'] == 'keyframe' and action['mode'] == 'assembly':
            phase += ' · ' + ('成功' if action['success'] else '未成功')
        self.phase.set_text((prefix + ' · ' if action else '') + phase)
        self.progress.set_width(frame['step'])
        pose, tool_faces = frame['pose'], []
        if pose is not None:
            key = (segment['kind'], segment['female'])
            if key not in self.tool_cache:
                self.tool_cache[key] = [part['vertices'][part['faces']]
                                        for part in self.model.probe_cells(*key)]
            for faces in self.tool_cache[key]:
                tool_faces.extend(self.model.transform(faces.reshape(-1, 3), pose).reshape(-1, 3, 3))
            self.tool_info.set_text('夹持物体：{} · {}    本步特征读数：{} 点'.format(
                NAMES[segment['kind']], '凹形' if segment['female'] else '凸形',
                frame.get('readouts', len(frame['measured']))))
            self.pose_info.set_text('工具位置 ({:.1f}, {:.1f}, {:.1f}) mm\n旋转向量 ({:.0f}, {:.0f}, {:.0f})°'.format(
                *list(pose[:3]), *list(np.rad2deg(pose[3:]))))
            center = np.asarray(pose)[:3]
            self.detail.set(xlim=(center[0]-19, center[0]+19), ylim=(center[1]-19, center[1]+19),
                            zlim=(center[2]-17, center[2]+17))
        else:
            self.tool_info.set_text('等待首个探索指令')
            self.pose_info.set_text('接触与估计只在实际获得之后显示')
            self.detail.set(xlim=(0, 120), ylim=(0, 80), zlim=(-20, 25))
        self.detail.set_box_aspect((38, 38, 34) if pose is not None else (120, 80, 45))
        known = np.asarray(state['points']).reshape(-1, 3)
        pending = np.asarray(frame['measured']).reshape(-1, 3)
        cloud = np.vstack([known, pending])
        cloud_colors = [COLORS[int(label)] if int(label) >= 0 else '#354154' for label in state['labels']]
        cloud_colors += ['#b8404d'] * len(pending)
        fresh = np.asarray(frame['fresh']).reshape(-1, 3)
        trail = np.asarray(frame['trail']).reshape(-1, 3)
        for index in range(2):
            self.tool_artists[index].set_verts(tool_faces)
            self.clouds[index]._offsets3d = tuple(cloud.T)
            self.clouds[index].set_color(cloud_colors if cloud_colors else '#354154')
            self.new_clouds[index]._offsets3d = tuple(fresh.T)
            self.trails[index].set_data(trail[:, 0], trail[:, 1])
            self.trails[index].set_3d_properties(trail[:, 2])
            for dimension, artist in enumerate(self.triads[index]):
                vertices = np.empty((0, 3)) if pose is None else np.vstack([
                    pose[:3], pose[:3] + self.model.rotation(pose[3:])[:, dimension] * 10.])
                artist.set_data(vertices[:, 0], vertices[:, 1])
                artist.set_3d_properties(vertices[:, 2])
        tracks = state['tracks']
        if tracks and pose is not None:
            selected = min(range(len(tracks)), key=lambda index: np.linalg.norm(np.asarray(tracks[index]['center'])[:2] - pose[:2]))
            track, scores = tracks[selected], np.asarray(tracks[selected]['scores'])
            relative = np.exp(-np.clip(scores - scores.min(), 0., 50.))
            self.match_title.set_text('局部观测簇 → 八类模板匹配')
            self.match_note.set_text('最近簇 #{} · {} 个点 · 更新于步骤 {}'.format(
                selected, track['count'], frame['step'] if frame['key'] else max(0, frame['step'] - 1)))
            for kind, bar in enumerate(self.bars):
                bar.set_width(relative[kind])
                self.match_values[kind].set_text('分数 {:.2f}'.format(scores[kind]))
        else:
            self.match_title.set_text('等待足够的接触证据')
            self.match_note.set_text('每个观测簇尝试八类模板，再做全局一对一指派')
            for bar, value in zip(self.bars, self.match_values):
                bar.set_width(0.)
                value.set_text('')
        self.figure.canvas.draw()
        return np.asarray(self.figure.canvas.buffer_rgba())[:, :, :3].copy()
