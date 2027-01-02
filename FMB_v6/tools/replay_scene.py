"""Post-run 3-D views of audit.npz. CPU controller never imports this module.

Geometry, part colours, joint offsets and rigid body reference frames correspond
with sim.scene. All modelling and camera parameters are in millimetres. Raster
lighting and view backgrounds are presentation choices, absent from physics.
"""

import moderngl as gl
import numpy as np
from scipy.spatial.transform import Rotation

from blind.geometry import ASSETS, FLIP, RACK_Z
from blind.kin import MODEL, fk, links

PINS = [
    (0.80, 0.35, 0.08),
    (0.81, 0.52, 0.06),
    (0.23, 0.59, 0.63),
    (0.78, 0.28, 0.16),
    (0.23, 0.44, 0.84),
    (0.075, 0.54, 0.42),
    (0.64, 0.36, 0.19),
    (0.95, 0.55, 0.09),
    (0.22, 0.62, 0.56),
]
GRAY = (0.58, 0.64, 0.71)
METAL = (0.51, 0.56, 0.63)
DARK = (0.092, 0.106, 0.133)
PAD = (0.035, 0.52, 0.64)
ORANGE = (1.0, 0.26, 0.018)
NEUTRAL = np.eye(3)


def unit(a):
    return np.asarray(a, dtype=float) / np.linalg.norm(a)


def model(p, R=NEUTRAL):
    A = np.eye(4, dtype=np.float32)
    A[:3, :3] = R
    A[:3, 3] = p
    return A


def ortho(pos, look, width, ratio, depth=1900.0):
    z = unit(look)
    x = unit(np.cross([0.0, 0.0, 1.0], z))
    y = np.cross(z, x)
    mat = np.array([x * 2.0 / width, y * 2.0 * ratio / width, -z / depth])
    return model(-mat @ pos, mat)


def box(p, dims):
    pts = (
        np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]) * np.asarray(dims) / 2 + p
    )
    quads = np.array([[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [1, 3, 7, 5], [0, 4, 6, 2]])
    return pts[quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)]


def normals(tris, smooth):
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.0e-12)
    face = np.repeat(n, 3, axis=0)
    if not smooth:
        return face
    _, i = np.unique(np.rint(tris.reshape(-1, 3) * 1000.0).astype("i4"), axis=0, return_inverse=True)
    acc = np.zeros((i.max() + 1, 3))
    np.add.at(acc, i, face)
    u = acc[i] / np.maximum(1.0e-10, np.linalg.norm(acc[i], axis=1, keepdims=True))
    return np.where((np.sum(u * face, axis=1) > 0.87)[:, None], u, face)


def geometry(origin, R):
    arrays = []

    def add(mesh, color, body=0, surface=0, smooth=False):
        tris = np.asarray(mesh, dtype=float).reshape(-1, 3, 3)
        a = tris.reshape(-1, 3)
        n = normals(tris, smooth)
        mat = np.broadcast_to([*color, body, surface], (len(a), 5))
        arrays.append(np.column_stack([a, n, mat]).astype("f4"))

    def cube(p, size, color, body=0, mat=0):
        add(box(p, size), color, body, mat)

    cube([302, -71, -14], [1020, 805, 28], (0.22, 0.26, 0.30), 0, 2)
    cube([465, -80, 208], [420, 660, 26], (0.14, 0.20, 0.27), 0, 2)
    for x in [286, 644]:
        for y in [-379, 219]:
            cube([x, y, 97.5], [35, 35, 195], METAL, 0, 1)
    cube([467, -246, RACK_Z - 18.5], [210, 210, 37], (0.38, 0.47, 0.54), 0, 3)
    h = origin[2] - 20.0 - 221.0
    for x in (7.0, 157.5):
        for y in (7.0, 157.5):
            cube([x, y, -20.0 - h * 0.5], [12, 12, h], METAL, 1, 1)
    with np.load(ASSETS / "plant.npz") as data:
        add(data["board"], GRAY, 1, 4)
        for k in range(9):
            add(data[f"{k}_mesh"], PINS[k], k + 2, 5)
    with np.load(ASSETS / "iiwa14/appearance.npz") as data:
        for name in data.files:
            idx = int(name[1])
            color = {"s": METAL, "o": ORANGE, "b": DARK}[name[-1]]
            add((data[name] + MODEL["links"][idx]["mesh_shift"]) * 1000.0, color, 11 + idx, 1, True)
    cube([0, 0, 64], [43, 45, 58], METAL, 18, 1)
    cube([0, 0, 117], [46, 75, 48], DARK, 18, 1)
    cube([0, 0, 146], [28, 68, 10], METAL, 18, 1)
    for i, s in enumerate([1, -1]):
        cube([0, s * 13, -22], [23, 14, 44], DARK, 19 + i, 1)
        cube([0, s * 12.25, 0], [27, 15.5, 27], METAL, 19 + i, 1)
        cube([0, s * 2.25, 0], [25, 4.5, 25], PAD, 19 + i, 6)
    return np.vstack(arrays)


VERT = """#version 330
uniform mat4 objectMat[21];
uniform mat4 view;
in vec3 vertex;
in vec3 normal;
in vec3 diffuse;
in float idx;
in float surface;
out vec3 xyz;
out vec3 norm;
out vec3 color;
out vec3 local;
flat out int code;
void main(){
 mat4 M=objectMat[int(idx)]; vec4 g=M*vec4(vertex,1.0);
 gl_Position=view*g;
 if(surface==1.0 && diffuse.r<.15) gl_Position.z+=.000009;
 xyz=g.xyz; norm=mat3(M)*normal; color=diffuse; code=int(surface);local=vertex;
}"""
DEPTH = """#version 330
void main(){}"""
LIT = """#version 330
uniform vec3 eye;
uniform vec3 light;
uniform mat4 sunlight;
uniform sampler2DShadow shadowTex;
in vec3 xyz;
in vec3 norm;
in vec3 color;
in vec3 local;
flat in int code;
out vec4 frag;
const vec2 disk[12]=vec2[](vec2(-.11,.34),vec2(.69,.52),vec2(-.48,-.69),vec2(.18,-.15),
vec2(-.8,.1),vec2(.52,-.77),vec2(.34,.9),vec2(-.47,.74),vec2(-.15,-.36),vec2(.87,-.16),vec2(-.8,-.37),vec2(.33,.27));
float shadow(vec3 n,float c) {
 vec4 proj=sunlight*vec4(xyz+n*.18,1.);
 vec3 p=proj.xyz*.5+.5;
 p.z-=.000065+.00007*(1.-c);
 float lum=0.;
 for (int i=0;i<12;i++) lum+=texture(shadowTex,p+vec3(disk[i]*(1.65/3072.),0.));
 return lum*(1./12.);
}
void main(){
 vec3 n=normalize(norm);
 if(dot(n,eye)<0.)n=-n;
 vec3 lit=color;
 if(code==2 && n.z>.94) {
   vec2 v=abs(fract(xyz.xy*.02+.5)-.5)/max(fwidth(xyz.xy*.02),vec2(.0001));
   float grid=1.-min(min(v.x,v.y),1.);
   lit+=vec3(.045)*grid;
 }
 if(code==6 && abs(abs(local.y)-.0)<.01) {
    vec2 p=abs(fract(local.xz/1.2)-.5);
    lit=mix(lit,vec3(.45,.95,1.),(.85-smoothstep(.024,.14,dot(p,p))*.85)*float(max(abs(local.x),abs(local.z))<12.));
 }
 float nl=clamp(dot(n,light),0.,1.);
 float vis=nl>.0?shadow(n,nl):0.;
 float key=nl*(.19+.81*vis);
 float sky=.5+.5*n.z;
 float fill=max(dot(n,normalize(vec3(.90,.48,.34))),0.);
 float fx=1.-pow(max(dot(n,eye),0.),.6);
 vec3 diffuse=(.29+.25*sky)*vec3(.90,.96,1.05)+fill*vec3(.22,.24,.26)+key*vec3(.82,.79,.73);
 float shine=code==1?.23:.072;
 float s1=pow(max(dot(n,normalize(eye+light)),0.),code==1?45.:30.)*vis;
 float s2=pow(max(dot(n,normalize(eye+vec3(.63,.77,.15))),0.),34.);
 vec3 C=pow(max(lit,vec3(.005)),vec3(2.2))*diffuse + vec3(shine*(s1+.44*s2));
 C+= (.012+.034*float(code==1))*pow(fx,1.7)*vec3(.78,.89,.98);
 if (code==4 && n.z<.03) C*=.57+.38*smoothstep(-16.,0.,local.z);
 if (code==5 && local.z< -19.95 && n.z<.7) C*=.82;
 if(code==3 && n.z>.9){
   vec2 d=mod(xyz.xy-vec2(397.,-176.)+35.,70.)-35.;
   C*=.94+.06*smoothstep(5.,24.,length(d));
 }
 C=pow(max(C,vec3(0.)),vec3(1./2.2));
 frag=vec4(clamp(C,0.,1.),1.);
}"""


class Scene:
    def __init__(self, origin, R, large=(1296, 738), small=(612, 414)):
        ctx = self.ctx = gl.create_standalone_context(backend="egl", require=330)
        self.gpu = ctx.info["GL_RENDERER"]
        self.trs = np.empty((21, 4, 4), "f4")
        self.trs[0] = np.eye(4)
        self.trs[1] = model(origin, R)
        buf = self.buf = ctx.buffer(geometry(origin, R).tobytes())
        self.depth = ctx.program(vertex_shader=VERT, fragment_shader=DEPTH)
        self.lit = ctx.program(vertex_shader=VERT, fragment_shader=LIT)
        self.mesh = ctx.vertex_array(
            self.lit, [(buf, "3f 3f 3f 1f 1f", "vertex", "normal", "diffuse", "idx", "surface")]
        )
        self.map = ctx.vertex_array(self.depth, [(buf, "3f 24x 1f 4x", "vertex", "idx")])
        self.tex = ctx.depth_texture((3072, 3072))
        self.tex.compare_func = "<="
        self.tex.repeat_x = False
        self.tex.repeat_y = False
        self.shadow = ctx.framebuffer(depth_attachment=self.tex)
        self.key = unit([-0.38, -0.58, 1.0])
        V = ortho(np.array([320.0, -70.0, 300.0]), self.key, 1430.0, 1.0)
        self.depth["view"].write(V.T.copy().tobytes())
        self.lit["sunlight"].write(V.T.copy().tobytes())
        self.lit["light"].value = tuple(self.key)
        self.lit["shadowTex"].value = 0
        self.targets = []
        for sz in (large, small):
            fb = ctx.simple_framebuffer(sz, components=4, samples=4, dtype="f1")
            out = ctx.simple_framebuffer(sz, components=4, dtype="f1")
            self.targets.append((fb, out))
        ctx.enable(gl.DEPTH_TEST)
        ctx.depth_func = "<="

    def position(self, joints, objects):
        transforms = self.trs
        transforms[2:11, :3, :3] = Rotation.from_quat(objects[:, 3:]).as_matrix()
        transforms[2:11, :3, 3] = objects[:, :3] * 1000.0
        transforms[2:11, 3, :] = [0, 0, 0, 1]
        for i, (p, R) in enumerate(links(joints[:7])):
            transforms[11 + i] = model(p, R)
        p, R = fk(joints[:7])
        F = R @ FLIP
        for i, s in enumerate([1.0, -1.0]):
            transforms[19 + i] = model(p + R[:, 1] * s * 1000.0 * joints[7 + i], F)
        poses = transforms.transpose(0, 2, 1).copy().tobytes()
        self.depth["objectMat"].write(poses)
        self.shadow.use()
        self.shadow.clear(depth=1.0)
        self.map.render()
        self.tex.use(0)
        self.lit["objectMat"].write(poses)
        return p, R

    def view(self, which, centre, eye, width):
        fb, out = self.targets[which]
        w, h = fb.size
        A = ortho(np.asarray(centre, float), eye, width, w / h)
        self.lit["view"].write(A.T.copy().tobytes())
        self.lit["eye"].value = tuple(unit(eye))
        fb.use()
        fb.clear(0.895, 0.918, 0.931, 1.0, depth=1.0)
        self.mesh.render()
        self.ctx.copy_framebuffer(out, fb)
        return np.frombuffer(out.read(components=3, alignment=1), np.uint8).reshape(h, w, 3)[::-1]

    def pair(self, joints, objects, focus, width, eye=(0.87, -1.0, 0.74)):
        self.position(joints, objects)
        main = self.view(0, focus, eye, width)
        whole = self.view(1, [241.0, -92.0, 373.0], [0.38, -1.0, 0.42], 1770.0)
        return main, whole
