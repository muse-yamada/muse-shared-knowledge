import json, struct
import numpy as np
from PIL import Image

GLB = "/home/hatch/workspace/muse-full-learning/evidence/forma_test_20261206/model.glb"
OUT = "/home/hatch/workspace/muse-full-learning/evidence/gsplat_test_20261206"
data = open(GLB, "rb").read()
jlen = struct.unpack("<I", data[12:16])[0]
gltf = json.loads(data[20:20+jlen]); bin_off = 20 + jlen + 8; buf = data[bin_off:]
def accessor(i):
    a = gltf["accessors"][i]; bv = gltf["bufferViews"][a["bufferView"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    ncomp = {"SCALAR":1,"VEC2":2,"VEC3":3}[a["type"]]
    dt = {5126:np.float32, 5123:np.uint16, 5125:np.uint32}[a["componentType"]]
    arr = np.frombuffer(buf, dtype=dt, count=a["count"]*ncomp, offset=off)
    return arr.reshape(a["count"], ncomp) if ncomp > 1 else arr
mesh = gltf["meshes"][0]["primitives"][0]
pos = accessor(mesh["attributes"]["POSITION"]).astype(np.float64)
idx = accessor(mesh["indices"]).astype(np.int64).reshape(-1, 3)
rng = np.random.default_rng(7)
v0, v1, v2 = pos[idx[:,0]], pos[idx[:,1]], pos[idx[:,2]]
nrm = np.cross(v1-v0, v2-v0); nrm /= (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12)
areas = 0.5*np.linalg.norm(np.cross(v1-v0, v2-v0), axis=1)
N = 4000
pick = rng.choice(len(idx), size=N, p=areas/areas.sum())
r1 = np.sqrt(rng.random(N))[:,None]; r2 = rng.random(N)[:,None]
pts = (1-r1)*v0[pick] + r1*(1-r2)*v1[pick] + r1*r2*v2[pick]
pn = nrm[pick]
pts -= pts.mean(0)
radius = np.linalg.norm(pts, axis=1).max()
base_rgb = np.array([0.85, 0.45, 0.20])
light = 0.55 + 0.45*np.clip(pn @ np.array([0.4, 0.8, 0.45]), 0, 1)
rgb = np.clip(base_rgb[None,:] * light[:,None], 0, 1)
S_WORLD = 0.05
scales3 = np.tile(np.array([S_WORLD, S_WORLD, S_WORLD*0.22]), (N,1))
def quat_to_R(q):
    w,x,y,z = q[:,0],q[:,1],q[:,2],q[:,3]
    R = np.empty((len(q),3,3))
    R[:,0,0]=1-2*(y*y+z*z); R[:,0,1]=2*(x*y-z*w);   R[:,0,2]=2*(x*z+y*w)
    R[:,1,0]=2*(x*y+z*w);   R[:,1,1]=1-2*(x*x+z*z); R[:,1,2]=2*(y*z-x*w)
    R[:,2,0]=2*(x*z-y*w);   R[:,2,1]=2*(y*z+x*w);   R[:,2,2]=1-2*(x*x+y*y)
    return R
zax = np.array([0,0,1.0]); q = np.zeros((N,4)); q[:,0]=1.0
cross = np.cross(np.broadcast_to(zax,(N,3)), pn); d = pn @ zax
ok = d > -0.9999
q[ok,0] = np.sqrt((1+d[ok])/2); q[ok,1:] = cross[ok]/(2*q[ok,0])[:,None]
R = quat_to_R(q)
cov3 = np.einsum("nij,nj,nkj->nik", R, scales3**2, R)
def render(az_deg, el_deg=22.0, W=384, H=384):
    az, el = np.radians(az_deg), np.radians(el_deg)
    cam = np.array([np.cos(el)*np.sin(az), np.sin(el), np.cos(el)*np.cos(az)]) * radius * 3.2
    fwd = -cam/np.linalg.norm(cam)
    right = np.cross(fwd, [0,1,0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    Wm = np.stack([right, up, fwd])
    rel = pts - cam
    pc = rel @ Wm.T
    focal = W * 1.1
    img = np.ones((H, W, 3)) * np.array([0.08, 0.09, 0.11])
    order = np.argsort(-pc[:,2])
    cov_cam = Wm @ cov3 @ Wm.T
    for i in order:
        x, y, z = pc[i]
        if z <= 0.05: continue
        J = np.array([[focal/z, 0, -focal*x/(z*z)], [0, focal/z, -focal*y/(z*z)]])
        c2 = J @ cov_cam[i] @ J.T
        c2[0,0] += 0.3; c2[1,1] += 0.3
        det = c2[0,0]*c2[1,1] - c2[0,1]**2
        if det <= 1e-9: continue
        conic = np.array([c2[1,1], -c2[0,1], c2[0,0]]) / det
        rad = 3.0*np.sqrt(max(c2[0,0], c2[1,1]))
        uu = W/2 + focal*x/z; vv = H/2 - focal*y/z
        x0, x1 = max(int(uu-rad),0), min(int(uu+rad)+1, W)
        y0, y1 = max(int(vv-rad),0), min(int(vv+rad)+1, H)
        if x0>=x1 or y0>=y1: continue
        ys, xs = np.mgrid[y0:y1, x0:x1]
        dx = xs-uu; dy = ys-vv
        power = -0.5*(conic[0]*dx*dx + conic[2]*dy*dy) - conic[1]*dx*dy
        alpha = 0.9*np.exp(np.clip(power, -12, 0))
        alpha[power < -9] = 0.0
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1]*(1-alpha[...,None]) + rgb[i]*alpha[...,None]
    return (np.clip(img,0,1)*255).astype(np.uint8)
for az in (20, 130):
    Image.fromarray(render(az)).save(f"{OUT}/render_v3_az{az}.png")
print("v3 renders done")
