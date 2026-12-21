#!/usr/bin/env python3
"""mdl2glb - convert Source engine models (.mdl v44-49 + .vvd + .vtx, VMT/VTF
materials) into self-contained glTF binary (.glb) files.

    python mdl2glb.py <model.mdl | folder> [more ...] [-o OUTDIR] [--preview]

Keeps: geometry, UVs, normals, skeleton + skin weights, flexes (as morph
targets), base-colour and normal textures.  Output is Y-up, metres, facing +Z.
Needs numpy and Pillow.
"""
import argparse
import io
import json
import os
import struct
import sys

import numpy as np
from PIL import Image

INCH = 0.0254
# These models are Z-up facing -Y.  glTF is Y-up facing +Z.
AXIS = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])


def cstr(buf, off):
    return buf[off:buf.index(b"\0", off)].decode("latin-1")


# ----------------------------------------------------------------------------
# MDL
# ----------------------------------------------------------------------------
VERTANIM = np.dtype([("index", "<u2"), ("speed", "u1"), ("side", "u1"),
                     ("delta", "<i2", 3), ("ndelta", "<i2", 3)])
VERTANIM_WRINKLE = np.dtype(VERTANIM.descr + [("wrinkle", "<i2")])


class Mdl:
    def __init__(self, path):
        d = self.d = open(path, "rb").read()

        def u(fmt, off):
            return struct.unpack_from("<" + fmt, d, off)

        ident, self.version, self.checksum = u("4sii", 0)
        if ident != b"IDST":
            raise ValueError("not a Source MDL (bad magic %r)" % ident)
        if not 44 <= self.version <= 49:
            raise ValueError("unsupported MDL version %d" % self.version)
        self.name = d[12:76].split(b"\0")[0].decode("latin-1")
        self.flags = u("i", 152)[0]

        nbones, boneidx = u("ii", 156)
        self.bones = []
        for i in range(nbones):
            o = boneidx + i * 216
            nameoff, parent = u("ii", o)
            self.bones.append({
                "name": cstr(d, o + nameoff),
                "parent": parent,
                "pos": np.array(u("3f", o + 32)),
                "quat": np.array(u("4f", o + 44)),
                "pose_to_bone": np.array(u("12f", o + 96)).reshape(3, 4),
            })

        ntex, texidx, ncd, cdidx, nskinref, nskinfam, skinidx, nbp, bpidx = u("9i", 204)
        self.textures = [cstr(d, texidx + i * 64 + u("i", texidx + i * 64)[0])
                         for i in range(ntex)]
        self.cdtextures = [cstr(d, u("i", cdidx + 4 * i)[0]) for i in range(ncd)]
        if nskinref * nskinfam:
            self.skins = np.frombuffer(d, "<i2", nskinref * nskinfam, skinidx
                                       ).reshape(nskinfam, nskinref)
        else:
            self.skins = np.arange(ntex, dtype=np.int16).reshape(1, -1)

        nflexdesc, flexdescidx = u("ii", 260)
        self.flexdescs = [cstr(d, flexdescidx + 4 * i + u("i", flexdescidx + 4 * i)[0])
                          for i in range(nflexdesc)]
        self.fixed_scale = u("f", 392)[0] if self.flags & (1 << 21) else 1.0 / 4096.0

        self.bodyparts = []
        for b in range(nbp):
            bo = bpidx + b * 16
            nameoff, nmodels, _base, modelidx = u("4i", bo)
            models = []
            for m in range(nmodels):
                mo = bo + modelidx + m * 148
                nmesh, meshidx, nverts, vertidx = u("4i", mo + 72)
                meshes = []
                for k in range(nmesh):
                    me = mo + meshidx + k * 116
                    material, _, mverts, voff, nflex, flexidx = u("6i", me)
                    flexes = []
                    for f in range(nflex):
                        fo = me + flexidx + f * 60
                        desc, = u("i", fo)
                        nva, vaidx, pair, vatype = u("iiiB", fo + 20)
                        dt = VERTANIM_WRINKLE if vatype == 1 else VERTANIM
                        flexes.append({"desc": desc, "pair": pair,
                                       "anims": np.frombuffer(d, dt, nva, fo + vaidx)})
                    meshes.append({"material": material, "numverts": mverts,
                                   "vertexoffset": voff, "flexes": flexes})
                models.append({"name": d[mo:mo + 64].split(b"\0")[0].decode("latin-1"),
                               "numverts": nverts, "vertexstart": vertidx // 48,
                               "meshes": meshes})
            self.bodyparts.append({"name": cstr(d, bo + nameoff), "models": models})

    def flex_deltas(self, anims):
        """Position deltas of a vertex animation, in Source units."""
        raw = anims["delta"]
        with np.errstate(all="ignore"):
            half = np.ascontiguousarray(raw).view("<f2").astype(np.float32)
        # Deltas are 16-bit fixed point in newer compiles and half floats in
        # older ones.  Fixed-point data read as half floats is garbage.
        if raw.size and (not np.isfinite(half).all() or np.abs(half).max() > 64.0):
            return raw.astype(np.float32) * self.fixed_scale, "fixed"
        if raw.size and np.abs(half).max() < 1e-3 and np.abs(raw).max() > 0:
            return raw.astype(np.float32) * self.fixed_scale, "fixed"
        return half, "half"


# ----------------------------------------------------------------------------
# VVD / VTX
# ----------------------------------------------------------------------------
VVD_VERT = np.dtype([("w", "<f4", 3), ("b", "u1", 3), ("nb", "u1"),
                     ("pos", "<f4", 3), ("nrm", "<f4", 3), ("uv", "<f4", 2)])
VTX_VERT = np.dtype([("bwi", "u1", 3), ("nb", "u1"), ("orig", "<u2"), ("bid", "i1", 3)])


def load_vvd(path):
    d = open(path, "rb").read()
    ident, _ver, checksum, _nlods = struct.unpack_from("<4siii", d, 0)
    if ident != b"IDSV":
        raise ValueError("not a VVD file: " + path)
    lodverts = struct.unpack_from("<8i", d, 16)
    nfix, fixoff, vstart, tstart = struct.unpack_from("<4i", d, 48)
    end = tstart if vstart < tstart <= len(d) else len(d)
    raw = np.frombuffer(d, VVD_VERT, (end - vstart) // 48, vstart)
    if nfix:
        parts = []
        for i in range(nfix):
            lod, src, num = struct.unpack_from("<3i", d, fixoff + 12 * i)
            if lod >= 0:
                parts.append(raw[src:src + num])
        raw = np.concatenate(parts)
    else:
        raw = raw[:lodverts[0]]
    return raw, checksum


def _strip_to_tris(idx):
    tris = []
    for i in range(len(idx) - 2):
        a, b, c = idx[i], idx[i + 1], idx[i + 2]
        if a == b or b == c or a == c:
            continue
        tris.extend((a, b, c) if i % 2 == 0 else (b, a, c))
    return np.array(tris, dtype=np.uint16)


def load_vtx(path):
    """Returns [bodypart][model][mesh] -> list of (orig_vertex_ids, tri_indices)
    for LOD 0."""
    d = open(path, "rb").read()
    version = struct.unpack_from("<i", d, 0)[0]
    if version != 7:
        raise ValueError("unsupported VTX version %d" % version)
    checksum, _nlods, _matrep, nbp, bpoff = struct.unpack_from("<5i", d, 16)

    def parse(sg_size, strip_size):
        out = []
        for b in range(nbp):
            bo = bpoff + b * 8
            nmodels, moff = struct.unpack_from("<ii", d, bo)
            models = []
            for m in range(nmodels):
                mo = bo + moff + m * 8
                nlods, loff = struct.unpack_from("<ii", d, mo)
                meshes = []
                if nlods:
                    lo = mo + loff
                    nmesh, meshoff = struct.unpack_from("<ii", d, lo)
                    for k in range(nmesh):
                        me = lo + meshoff + k * 9
                        nsg, sgoff = struct.unpack_from("<ii", d, me)
                        groups = []
                        for s in range(nsg):
                            so = me + sgoff + s * sg_size
                            nv, voff, ni, ioff, ns, stoff = struct.unpack_from("<6i", d, so)
                            if (min(nv, ni, ns) < 0 or so + voff + nv * 9 > len(d)
                                    or so + ioff + ni * 2 > len(d)
                                    or so + stoff + ns * strip_size > len(d)):
                                raise ValueError("strip group out of bounds")
                            verts = np.frombuffer(d, VTX_VERT, nv, so + voff)
                            idx = np.frombuffer(d, "<u2", ni, so + ioff)
                            if ni and idx.max() >= nv:
                                raise ValueError("strip group index out of range")
                            tris, total = [], 0
                            for t in range(ns):
                                st = so + stoff + t * strip_size
                                sni, sio, _snv, _svo, _nb, sflags = struct.unpack_from(
                                    "<4ihB", d, st)
                                if sni < 0 or sio < 0 or sio + sni > ni:
                                    raise ValueError("strip out of range")
                                total += sni
                                part = idx[sio:sio + sni]
                                if sflags & 2 and not sflags & 1:
                                    part = _strip_to_tris(part)
                                elif sni % 3:
                                    raise ValueError("triangle list not a multiple of 3")
                                tris.append(part)
                            if total != ni:
                                raise ValueError("strips do not cover the index buffer")
                            groups.append((verts["orig"].astype(np.int64),
                                           np.concatenate(tris).astype(np.int64)
                                           if tris else np.zeros(0, np.int64)))
                        meshes.append(groups)
                models.append(meshes)
            out.append(models)
        return out

    last = None
    for sizes in ((25, 27), (33, 35)):   # second layout: MDL v49 with topology fields
        try:
            return parse(*sizes), checksum
        except (ValueError, struct.error) as exc:
            last = exc
    raise ValueError("could not parse VTX: %s" % last)


# ----------------------------------------------------------------------------
# VMT / VTF
# ----------------------------------------------------------------------------
def parse_vmt(path):
    out = {}
    with open(path, "r", encoding="latin-1") as fh:
        lines = fh.read().splitlines()
    if lines:
        out["shader"] = lines[0].strip().strip('"').lower()
    for line in lines[1:]:
        line = line.split("//")[0].strip()
        if not line or line in "{}":
            continue
        if line.startswith('"'):
            end = line.find('"', 1)
            key, rest = line[1:end], line[end + 1:].strip()
        else:
            parts = line.split(None, 1)
            key, rest = parts[0], (parts[1] if len(parts) > 1 else "")
        out[key.lower()] = rest.strip().strip('"')
    return out


def _dxt_colors(blocks, force_four):
    n = len(blocks)
    c = np.ascontiguousarray(blocks[:, :4]).view("<u2").astype(np.uint32)
    c0, c1 = c[:, 0], c[:, 1]

    def rgb(v):
        r, g, b = (v >> 11) & 31, (v >> 5) & 63, v & 31
        return np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], -1)

    p0, p1 = rgb(c0), rgb(c1)
    four = np.ones(n, bool) if force_four else c0 > c1
    pal = np.empty((n, 4, 4), np.uint8)
    pal[:, 0, :3], pal[:, 1, :3] = p0, p1
    pal[:, 2, :3] = np.where(four[:, None], (2 * p0 + p1) // 3, (p0 + p1) // 2)
    pal[:, 3, :3] = np.where(four[:, None], (p0 + 2 * p1) // 3, 0)
    pal[:, :, 3] = 255
    pal[:, 3, 3] = np.where(four, 255, 0)
    bits = np.ascontiguousarray(blocks[:, 4:8]).view("<u4")[:, 0]
    idx = (bits[:, None] >> (2 * np.arange(16, dtype=np.uint32))) & 3
    return pal[np.arange(n)[:, None], idx]              # (n, 16, 4)


def _dxt5_alpha(blocks):
    n = len(blocks)
    a0 = blocks[:, 0].astype(np.int32)
    a1 = blocks[:, 1].astype(np.int32)
    pal = np.empty((n, 8), np.int32)
    pal[:, 0], pal[:, 1] = a0, a1
    eight = a0 > a1
    for i in range(2, 8):
        hi = ((8 - i) * a0 + (i - 1) * a1) // 7
        lo = ((6 - i) * a0 + (i - 1) * a1) // 5 if i < 6 else np.full(n, 0 if i == 6 else 255)
        pal[:, i] = np.where(eight, hi, lo)
    padded = np.zeros((n, 8), np.uint8)
    padded[:, :6] = blocks[:, 2:8]
    bits = padded.view("<u8")[:, 0]
    idx = (bits[:, None] >> (3 * np.arange(16, dtype=np.uint64))) & 7
    return pal[np.arange(n)[:, None], idx.astype(np.intp)].astype(np.uint8)


def _blocks_to_image(px, w, h):
    bw, bh = max(1, (w + 3) // 4), max(1, (h + 3) // 4)
    img = px.reshape(bh, bw, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 4)
    return img[:h, :w]


VTF_BPP = {0: 4, 1: 4, 2: 3, 3: 3, 11: 4, 12: 4, 16: 4}       # uncompressed
VTF_BLOCK = {13: 8, 14: 16, 15: 16, 20: 8}                     # DXT block bytes


def load_vtf(path):
    """Decodes the largest mip of the first frame to an RGBA uint8 array."""
    d = open(path, "rb").read()
    if d[:4] != b"VTF\0":
        raise ValueError("not a VTF file: " + path)
    vmaj, vmin, hsize = struct.unpack_from("<III", d, 4)
    w, h, flags, frames = struct.unpack_from("<HHIH", d, 16)
    fmt, mips = struct.unpack_from("<iB", d, 52)
    lowfmt, lw, lh = struct.unpack_from("<iBB", d, 57)
    faces = 6 if flags & 0x4000 else 1

    def size(fm, ww, hh):
        if fm in VTF_BLOCK:
            return max(1, (ww + 3) // 4) * max(1, (hh + 3) // 4) * VTF_BLOCK[fm]
        if fm in VTF_BPP:
            return ww * hh * VTF_BPP[fm]
        raise ValueError("unsupported VTF image format %d in %s" % (fm, path))

    start = None
    if (vmaj, vmin) >= (7, 3):
        nres = struct.unpack_from("<I", d, 68)[0]
        for i in range(nres):
            tag, rflags, off = struct.unpack_from("<3sBI", d, 80 + 8 * i)
            if tag == b"\x30\0\0":
                start = off
    if start is None:
        start = hsize + (size(lowfmt, lw, lh) if lowfmt != -1 and lw and lh else 0)
    for m in range(mips - 1, 0, -1):                # mips are stored smallest first
        start += size(fmt, max(1, w >> m), max(1, h >> m)) * frames * faces
    data = np.frombuffer(d, np.uint8, size(fmt, w, h), start)

    if fmt in VTF_BLOCK:
        blocks = data.reshape(-1, VTF_BLOCK[fmt])
        if fmt in (13, 20):
            px = _dxt_colors(blocks, False)
            if fmt == 13:
                px[..., 3] = 255
        else:
            px = _dxt_colors(blocks[:, 8:], True)
            if fmt == 15:
                px[..., 3] = _dxt5_alpha(blocks)
            else:                                    # DXT3: explicit 4-bit alpha
                bits = np.ascontiguousarray(blocks[:, :8]).view("<u8")[:, 0]
                a = (bits[:, None] >> (4 * np.arange(16, dtype=np.uint64))) & 15
                px[..., 3] = (a * 17).astype(np.uint8)
        return np.ascontiguousarray(_blocks_to_image(px, w, h))
    px = data.reshape(h, w, VTF_BPP[fmt])
    order = {0: [0, 1, 2, 3], 1: [3, 2, 1, 0], 2: [0, 1, 2], 3: [2, 1, 0],
             11: [1, 2, 3, 0], 12: [2, 1, 0, 3], 16: [2, 1, 0]}[fmt]
    out = np.full((h, w, 4), 255, np.uint8)
    out[..., :len(order)] = px[..., order]
    return out


class Materials:
    def __init__(self, root, max_tex, log):
        self.root, self.max_tex, self.log = root, max_tex, log

    def _find(self, rel, ext):
        if not self.root:
            return None
        p = os.path.join(self.root, rel.replace("\\", "/").strip("/") + ext)
        return p if os.path.isfile(p) else None

    def image(self, rel, normal=False, keep_alpha=False):
        path = self._find(rel[:-4] if rel.lower().endswith(".vtf") else rel, ".vtf")
        if not path:
            self.log("    ! texture not found: %s.vtf" % rel)
            return None
        rgba = load_vtf(path)
        if normal:
            if max(rgba.shape[:2]) <= 32:
                return None                           # flat placeholder map
            rgba = rgba.copy()
            rgba[..., 1] = 255 - rgba[..., 1]         # DirectX -> OpenGL convention
        img = Image.fromarray(rgba, "RGBA")
        if not keep_alpha or normal:
            img = img.convert("RGB")
        if max(img.size) > self.max_tex:
            f = self.max_tex / max(img.size)
            img = img.resize((max(1, round(img.width * f)), max(1, round(img.height * f))),
                             Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, "PNG")
        return buf.getvalue()

    def resolve(self, name, cdpaths):
        for cd in cdpaths:
            p = self._find(os.path.join(cd, name), ".vmt")
            if p:
                return parse_vmt(p)
        self.log("    ! material not found: %s (searched %s)" % (name, ", ".join(cdpaths)))
        return None


# ----------------------------------------------------------------------------
# GLB writer
# ----------------------------------------------------------------------------
class Glb:
    def __init__(self):
        self.bin = bytearray()
        self.j = {"asset": {"version": "2.0", "generator": "mdl2glb"},
                  "scene": 0, "scenes": [{"nodes": []}], "nodes": [], "meshes": [],
                  "materials": [], "accessors": [], "bufferViews": []}

    def view(self, data, target=None):
        while len(self.bin) % 4:
            self.bin.append(0)
        v = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data)}
        if target:
            v["target"] = target
        self.bin += data
        self.j["bufferViews"].append(v)
        return len(self.j["bufferViews"]) - 1

    def accessor(self, arr, kind, target=None, minmax=False):
        comp = {"float32": 5126, "uint32": 5125, "uint16": 5123, "uint8": 5121}[arr.dtype.name]
        a = {"bufferView": self.view(np.ascontiguousarray(arr).tobytes(), target),
             "componentType": comp, "count": len(arr), "type": kind}
        if minmax:
            flat = arr.reshape(len(arr), -1)
            a["min"] = [float(x) for x in flat.min(0)]
            a["max"] = [float(x) for x in flat.max(0)]
        self.j["accessors"].append(a)
        return len(self.j["accessors"]) - 1

    def image(self, png, name):
        self.j.setdefault("samplers", [{"magFilter": 9729, "minFilter": 9987,
                                        "wrapS": 10497, "wrapT": 10497}])
        self.j.setdefault("images", []).append(
            {"bufferView": self.view(png), "mimeType": "image/png", "name": name})
        self.j.setdefault("textures", []).append(
            {"sampler": 0, "source": len(self.j["images"]) - 1})
        return len(self.j["textures"]) - 1

    def write(self, path):
        j = {k: v for k, v in self.j.items() if v != []}
        while len(self.bin) % 4:
            self.bin.append(0)
        j["buffers"] = [{"byteLength": len(self.bin)}]
        js = json.dumps(j, separators=(",", ":")).encode("utf-8")
        js += b" " * (-len(js) % 4)
        with open(path, "wb") as fh:
            fh.write(struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(self.bin)))
            fh.write(struct.pack("<I4s", len(js), b"JSON") + js)
            fh.write(struct.pack("<I4s", len(self.bin), b"BIN\0") + bytes(self.bin))


# ----------------------------------------------------------------------------
# Conversion
# ----------------------------------------------------------------------------
def find_materials_root(mdl_path):
    p = os.path.dirname(os.path.abspath(mdl_path))
    while True:
        parent, leaf = os.path.split(p)
        if leaf.lower() == "models":
            cand = os.path.join(parent, "materials")
            return cand if os.path.isdir(cand) else None
        if parent == p:
            return None
        p = parent


def vmt_flag(vmt, key):
    try:
        return float(vmt.get(key, "0")) != 0
    except ValueError:
        return False


def convert(mdl_path, out_path, mat_root=None, scale=INCH, max_tex=2048, log=print):
    mdl = Mdl(mdl_path)
    base = os.path.splitext(mdl_path)[0]
    verts, vvd_sum = load_vvd(base + ".vvd")
    vtx_path = next((base + e for e in (".dx90.vtx", ".dx80.vtx", ".sw.vtx", ".vtx")
                     if os.path.isfile(base + e)), None)
    if not vtx_path:
        raise FileNotFoundError("no .vtx file next to " + mdl_path)
    vtx, vtx_sum = load_vtx(vtx_path)
    if vvd_sum != mdl.checksum or vtx_sum != mdl.checksum:
        log("    ! checksum mismatch between mdl/vvd/vtx - files may not belong together")

    mats = Materials(mat_root or find_materials_root(mdl_path), max_tex, log)
    log("  %s  (MDL v%d, %d bones, %d vertices, %d flex shapes)" % (
        mdl.name, mdl.version, len(mdl.bones), len(verts), len(mdl.flexdescs)))

    g = Glb()
    skinned = len(mdl.bones) > 1
    nb = len(mdl.bones)

    if skinned:
        ibm = np.zeros((nb, 4, 4), np.float32)
        for i, b in enumerate(mdl.bones):
            q = b["quat"] / (np.linalg.norm(b["quat"]) or 1.0)
            g.j["nodes"].append({
                "name": b["name"],
                "translation": [float(x) for x in scale * (AXIS @ b["pos"])],
                "rotation": [float(x) for x in AXIS @ q[:3]] + [float(q[3])],
            })
            m = np.eye(4)
            m[:3, :3] = AXIS @ b["pose_to_bone"][:, :3] @ AXIS.T
            m[:3, 3] = scale * (AXIS @ b["pose_to_bone"][:, 3])
            ibm[i] = m.T                              # glTF matrices are column-major
        for i, b in enumerate(mdl.bones):
            if b["parent"] >= 0:
                g.j["nodes"][b["parent"]].setdefault("children", []).append(i)
            else:
                g.j["scenes"][0]["nodes"].append(i)
        roots = [i for i, b in enumerate(mdl.bones) if b["parent"] < 0]
        g.j["skins"] = [{"joints": list(range(nb)),
                         "inverseBindMatrices": g.accessor(ibm, "MAT4")}]
        if len(roots) == 1:
            g.j["skins"][0]["skeleton"] = roots[0]

    mat_index = {}

    def material(tex_id):
        if tex_id in mat_index:
            return mat_index[tex_id]
        name = mdl.textures[tex_id] if 0 <= tex_id < len(mdl.textures) else "missing"
        vmt = mats.resolve(name, mdl.cdtextures) or {}
        blend = vmt_flag(vmt, "$translucent") or vmt_flag(vmt, "$additive")
        mask = vmt_flag(vmt, "$alphatest")
        try:
            shiny = float(vmt.get("$phongboost", "0")) >= 1.0 and vmt_flag(vmt, "$phong")
        except ValueError:
            shiny = False
        m = {"name": name, "pbrMetallicRoughness": {
            "metallicFactor": 0.0, "roughnessFactor": 0.45 if shiny else 0.85}}
        if vmt.get("$basetexture"):
            png = mats.image(vmt["$basetexture"], keep_alpha=blend or mask)
            if png:
                m["pbrMetallicRoughness"]["baseColorTexture"] = {
                    "index": g.image(png, os.path.basename(vmt["$basetexture"]))}
        if vmt.get("$bumpmap"):
            png = mats.image(vmt["$bumpmap"], normal=True)
            if png:
                m["normalTexture"] = {"index": g.image(png, os.path.basename(vmt["$bumpmap"]))}
        if blend:
            m["alphaMode"] = "BLEND"
        elif mask:
            m["alphaMode"] = "MASK"
            try:
                m["alphaCutoff"] = float(vmt.get("$alphatestreference", "0.5"))
            except ValueError:
                pass
        if vmt_flag(vmt, "$nocull"):
            m["doubleSided"] = True
        g.j["materials"].append(m)
        mat_index[tex_id] = len(g.j["materials"]) - 1
        log("    material %-12s base=%s%s" % (
            name, vmt.get("$basetexture", "(none)"),
            "  +normal map" if "normalTexture" in m else ""))
        return mat_index[tex_id]

    stats = {"tris": 0, "verts": 0, "morphs": 0, "meshes": 0}
    flex_mode = set()
    for bi, bp in enumerate(mdl.bodyparts):
        choice = next((i for i, m in enumerate(bp["models"]) if m["meshes"]), None)
        if choice is None:
            continue
        if len(bp["models"]) > 1:
            log("    bodygroup '%s': using '%s' of %s" % (
                bp["name"], bp["models"][choice]["name"],
                [m["name"] or "(blank)" for m in bp["models"]]))
        model = bp["models"][choice]
        for ki, mesh in enumerate(model["meshes"]):
            groups = vtx[bi][choice][ki] if ki < len(vtx[bi][choice]) else []
            ids = [o[t] for o, t in groups if len(t)]
            if not ids:
                continue
            local = np.concatenate(ids)               # mesh-local vertex id per corner
            used, inv = np.unique(local, return_inverse=True)
            tri = inv.reshape(-1, 3)[:, [0, 2, 1]]    # Source winds clockwise
            v = verts[model["vertexstart"] + mesh["vertexoffset"] + used]

            pos = (scale * (v["pos"] @ AXIS.T)).astype(np.float32)
            nrm = v["nrm"] @ AXIS.T
            ln = np.linalg.norm(nrm, axis=1, keepdims=True)
            nrm = np.where(ln > 1e-6, nrm / np.maximum(ln, 1e-6), [0.0, 1.0, 0.0]).astype(np.float32)
            attrs = {"POSITION": g.accessor(pos, "VEC3", 34962, True),
                     "NORMAL": g.accessor(nrm, "VEC3", 34962),
                     "TEXCOORD_0": g.accessor(v["uv"].astype(np.float32), "VEC2", 34962)}
            if skinned:
                w = np.zeros((len(v), 4), np.float32)
                j = np.zeros((len(v), 4), np.uint16 if nb > 255 else np.uint8)
                for c in range(3):
                    on = v["nb"] > c
                    w[on, c] = v["w"][on, c]
                    j[on, c] = v["b"][on, c]
                w[w.sum(1) <= 0, 0] = 1.0
                w /= w.sum(1, keepdims=True)
                j[w == 0] = 0
                attrs["JOINTS_0"] = g.accessor(j, "VEC4", 34962)
                attrs["WEIGHTS_0"] = g.accessor(w, "VEC4", 34962)

            tex_id = int(mdl.skins[0][mesh["material"]]) if mesh["material"] < mdl.skins.shape[1] else -1
            flat = tri.astype(np.uint32 if len(used) > 65535 else np.uint16).reshape(-1)
            prim = {"attributes": attrs, "indices": g.accessor(flat, "SCALAR", 34963),
                    "material": material(tex_id)}
            gmesh = {"name": "%s_%s" % (bp["name"] or "body", mdl.textures[tex_id]
                                        if 0 <= tex_id < len(mdl.textures) else ki),
                     "primitives": [prim]}

            # flexes -> morph targets
            targets = {}
            lookup = np.full(mesh["numverts"], -1, np.int64)
            lookup[used] = np.arange(len(used))
            for fx in mesh["flexes"]:
                a = fx["anims"]
                if not len(a):
                    continue
                delta, mode = mdl.flex_deltas(a)
                flex_mode.add(mode)
                at = lookup[a["index"]]
                ok = at >= 0
                delta = scale * (delta[ok] @ AXIS.T)
                side = a["side"][ok].astype(np.float32)[:, None] / 255.0
                parts = [(fx["desc"], delta)]
                if fx["pair"]:                         # stereo shape: split left/right
                    parts = [(fx["desc"], delta * (1.0 - side)), (fx["pair"], delta * side)]
                for desc, dl in parts:
                    tgt = targets.setdefault(desc, np.zeros((len(used), 3), np.float32))
                    np.add.at(tgt, at[ok], dl.astype(np.float32))
            if targets:
                order = sorted(targets)
                prim["targets"] = [{"POSITION": g.accessor(targets[k], "VEC3", 34962, True)}
                                   for k in order]
                gmesh["weights"] = [0.0] * len(order)
                gmesh["extras"] = {"targetNames": [mdl.flexdescs[k] if k < len(mdl.flexdescs)
                                                   else "flex%d" % k for k in order]}
                stats["morphs"] += len(order)

            g.j["meshes"].append(gmesh)
            node = {"name": gmesh["name"], "mesh": len(g.j["meshes"]) - 1}
            if skinned:
                node["skin"] = 0
            g.j["nodes"].append(node)
            g.j["scenes"][0]["nodes"].append(len(g.j["nodes"]) - 1)
            stats["tris"] += len(tri)
            stats["verts"] += len(used)
            stats["meshes"] += 1

    if not stats["meshes"]:
        raise ValueError("model has no renderable meshes")
    g.write(out_path)
    log("    -> %s  (%d meshes, %d triangles, %d vertices, %d morph targets%s, %.1f MB)" % (
        out_path, stats["meshes"], stats["tris"], stats["verts"], stats["morphs"],
        " [%s deltas]" % "/".join(sorted(flex_mode)) if flex_mode else "",
        os.path.getsize(out_path) / 1e6))
    return out_path


# ----------------------------------------------------------------------------
# Preview: reads the .glb back and software-renders it, so the picture shows
# what the written file really contains (skinning included).
# ----------------------------------------------------------------------------
def read_glb(path):
    d = open(path, "rb").read()
    jlen = struct.unpack_from("<I", d, 12)[0]
    j = json.loads(d[20:20 + jlen])
    bin_ = d[28 + jlen:]
    comp = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

    def acc(i):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        n = width[a["type"]]
        arr = np.frombuffer(bin_, comp[a["componentType"]], a["count"] * n,
                            bv.get("byteOffset", 0) + a.get("byteOffset", 0))
        return arr.reshape(a["count"], n) if n > 1 else arr

    def image(i):
        bv = j["bufferViews"][j["images"][i]["bufferView"]]
        raw = bin_[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]]
        return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))

    return j, acc, image


def _node_globals(j):
    def local(n):
        m = np.eye(4)
        if "rotation" in n:
            x, y, z, w = n["rotation"]
            m[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        if "scale" in n:
            m[:3, :3] *= np.array(n["scale"])
        if "translation" in n:
            m[:3, 3] = n["translation"]
        return m

    out = {}

    def walk(i, parent):
        out[i] = parent @ local(j["nodes"][i])
        for c in j["nodes"][i].get("children", []):
            walk(c, out[i])

    for r in j["scenes"][0]["nodes"]:
        walk(r, np.eye(4))
    return out


def render_preview(glb_path, png_path, size=900):
    j, acc, image = read_glb(glb_path)
    glob = _node_globals(j)
    parts, worst = [], 0.0
    for ni, node in enumerate(j["nodes"]):
        if "mesh" not in node:
            continue
        for prim in j["meshes"][node["mesh"]]["primitives"]:
            at = prim["attributes"]
            pos = np.c_[acc(at["POSITION"]).astype(np.float64), np.ones(len(acc(at["POSITION"])))]
            nrm = acc(at["NORMAL"]).astype(np.float64)
            if "skin" in node:
                skin = j["skins"][node["skin"]]
                ibm = acc(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
                jm = np.array([glob[jn] for jn in skin["joints"]]) @ ibm
                jj, ww = acc(at["JOINTS_0"]), acc(at["WEIGHTS_0"])
                sk = np.einsum("vk,vkab->vab", ww, jm[jj])
                moved = np.einsum("vab,vb->va", sk, pos)
                worst = max(worst, float(np.abs(moved - pos).max()))
                pos, nrm = moved, np.einsum("vab,vb->va", sk[:, :3, :3], nrm)
            else:
                pos = pos @ glob[ni].T
                nrm = nrm @ glob[ni][:3, :3].T
            mat = j["materials"][prim["material"]]
            tex = mat["pbrMetallicRoughness"].get("baseColorTexture")
            parts.append((pos[:, :3], nrm, acc(at["TEXCOORD_0"]),
                          acc(prim["indices"]).reshape(-1, 3).astype(np.int64),
                          image(j["textures"][tex["index"]]["source"]) if tex else None,
                          mat.get("doubleSided", False)))

    allp = np.concatenate([p[0] for p in parts])
    lo, hi = allp.min(0), allp.max(0)
    centre, extent = (lo + hi) / 2, float((hi - lo).max()) or 1.0
    views = [("front", np.eye(3)),
             ("three-quarter", np.array([[0.7071, 0, -0.7071], [0, 1, 0], [0.7071, 0, 0.7071]])),
             ("back", np.array([[-1.0, 0, 0], [0, 1, 0], [0, 0, -1]]))]
    sheet = np.full((size, size * len(views), 3), 46, np.uint8)
    light = np.array([0.35, 0.45, 0.82])
    light /= np.linalg.norm(light)
    agree = total = 0
    for vi, (_name, rot) in enumerate(views):
        img = sheet[:, vi * size:(vi + 1) * size]
        zbuf = np.full((size, size), -np.inf)
        k = size * 0.92 / extent
        for pos, nrm, uv, tri, tex, double in parts:
            p = (pos - centre) @ rot.T
            n = nrm @ rot.T
            sx, sy, sz = p[:, 0] * k + size / 2, size / 2 - p[:, 1] * k, p[:, 2]
            a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
            area = (sx[b] - sx[a]) * (sy[c] - sy[a]) - (sx[c] - sx[a]) * (sy[b] - sy[a])
            if vi == 0:                                # winding vs. stored normals
                fn = np.cross(pos[b] - pos[a], pos[c] - pos[a])
                dots = np.einsum("ij,ij->i", fn, nrm[a] + nrm[b] + nrm[c])
                agree += int((dots > 0).sum())
                total += int((dots != 0).sum())
            keep = np.abs(area) > 1e-9 if double else area < -1e-9   # y is flipped on screen
            for t in np.nonzero(keep)[0]:
                i0, i1, i2 = tri[t]
                x0, x1 = int(max(0, np.floor(min(sx[i0], sx[i1], sx[i2])))), int(min(size - 1, np.ceil(max(sx[i0], sx[i1], sx[i2]))))
                y0, y1 = int(max(0, np.floor(min(sy[i0], sy[i1], sy[i2])))), int(min(size - 1, np.ceil(max(sy[i0], sy[i1], sy[i2]))))
                if x0 > x1 or y0 > y1:
                    continue
                gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
                w0 = ((sx[i1] - gx) * (sy[i2] - gy) - (sx[i2] - gx) * (sy[i1] - gy)) / area[t]
                w1 = ((sx[i2] - gx) * (sy[i0] - gy) - (sx[i0] - gx) * (sy[i2] - gy)) / area[t]
                w2 = 1.0 - w0 - w1
                z = w0 * sz[i0] + w1 * sz[i1] + w2 * sz[i2]
                zs = zbuf[y0:y1 + 1, x0:x1 + 1]
                m = (w0 >= 0) & (w1 >= 0) & (w2 >= 0) & (z > zs)
                if not m.any():
                    continue
                if tex is not None:
                    uu = w0 * uv[i0, 0] + w1 * uv[i1, 0] + w2 * uv[i2, 0]
                    vv = w0 * uv[i0, 1] + w1 * uv[i1, 1] + w2 * uv[i2, 1]
                    col = tex[(np.floor(vv[m] * tex.shape[0]).astype(int)) % tex.shape[0],
                              (np.floor(uu[m] * tex.shape[1]).astype(int)) % tex.shape[1]].astype(float)
                else:
                    col = np.full((int(m.sum()), 3), 190.0)
                nn = (w0[m, None] * n[i0] + w1[m, None] * n[i1] + w2[m, None] * n[i2])
                nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
                shade = 0.62 + 0.38 * np.clip(np.abs(nn @ light) if double else nn @ light, 0, 1)
                zs[m] = z[m]
                img[y0:y1 + 1, x0:x1 + 1][m] = np.clip(col * shade[:, None], 0, 255)
    Image.fromarray(sheet).save(png_path)
    return {"size_m": [round(float(x), 3) for x in hi - lo],
            "winding_agreement": round(agree / total, 4) if total else None,
            "bind_pose_error_m": worst}


# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("inputs", nargs="+", help=".mdl files, or folders to search for them")
    ap.add_argument("-o", "--out", default="out", help="output folder (default: ./out)")
    ap.add_argument("--materials", help="materials root (default: found next to 'models')")
    ap.add_argument("--scale", type=float, default=INCH,
                    help="metres per Source unit (default 0.0254)")
    ap.add_argument("--max-tex", type=int, default=2048, help="largest texture edge to embed")
    ap.add_argument("--preview", action="store_true", help="also render a PNG contact sheet")
    args = ap.parse_args(argv)

    todo = []
    for inp in args.inputs:
        if os.path.isdir(inp):
            for root, _dirs, files in os.walk(inp):
                todo += [os.path.join(root, f) for f in sorted(files) if f.lower().endswith(".mdl")]
        else:
            todo.append(inp)
    if not todo:
        sys.exit("no .mdl files found")
    os.makedirs(args.out, exist_ok=True)
    failed = 0
    for path in todo:
        out = os.path.join(args.out, os.path.splitext(os.path.basename(path))[0] + ".glb")
        print(path)
        try:
            convert(path, out, args.materials, args.scale, args.max_tex)
            if args.preview:
                info = render_preview(out, out[:-4] + "_preview.png")
                print("    preview: %s  %s" % (out[:-4] + "_preview.png", json.dumps(info)))
        except Exception as exc:                       # keep going with the other models
            failed += 1
            print("    FAILED: %s: %s" % (type(exc).__name__, exc))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
