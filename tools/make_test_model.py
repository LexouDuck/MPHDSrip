"""Write a tiny synthetic MPH model (+ animation) for smoke tests: two nodes, a textured
quad-cube on the root and a triangle strip on the child, one node animation."""
import os
import struct
import sys


def fx(v):
    return int(round(v * 4096))


def build(out_dir):
    os.makedirs(os.path.join(out_dir, "models"), exist_ok=True)
    body = bytearray(b"\0" * 100)        # header filled at the end

    def align():
        while len(body) % 4:
            body.append(0)

    # texture: 8x8 4bpp checker, palette 16 colours
    align()
    img_off = len(body)
    for y in range(8):
        for x in range(0, 8, 2):
            a = 1 + ((x // 2 + y) % 2)
            b = 3 if y < 4 else 4
            body.append(a | (b << 4))
    align()
    pal_off = len(body)
    for i in range(16):
        body += struct.pack("<H", [0, 0x001F, 0x03E0, 0x7C00, 0x7FFF][i % 5])
    tex_hdr = len(body)
    body += struct.pack("<BBHHH IIIIIIIBBH", 1, 0, 8, 8, 0, img_off, 32, 0, 0, 0, 0, 0, 0, 0, 0)
    pal_hdr = len(body)
    body += struct.pack("<IIII", pal_off, 32, 0, 0)

    # display lists
    def pack_cmds(cmds):
        out = bytearray()
        for i in range(0, len(cmds), 4):
            grp = cmds[i:i + 4]
            ops = [c[0] for c in grp] + [0] * (4 - len(grp))
            out += struct.pack("<I", ops[0] | ops[1] << 8 | ops[2] << 16 | ops[3] << 24)
            for c in grp:
                for a in c[1]:
                    out += struct.pack("<I", a & 0xFFFFFFFF)
        return out

    def v16(x, y, z):
        return (0x23, [(fx(x) & 0xFFFF) | ((fx(y) & 0xFFFF) << 16), fx(z) & 0xFFFF])

    def tc(s, t):
        return (0x22, [(int(s * 16) & 0xFFFF) | ((int(t * 16) & 0xFFFF) << 16)])

    quad = [(0x14, [0]), (0x40, [1]),
            tc(0, 0), v16(-0.5, 0, 0.5), tc(8, 0), v16(0.5, 0, 0.5), tc(8, 8), v16(0.5, 1, 0.5), tc(0, 8), v16(-0.5, 1, 0.5),
            (0x41, [])]
    strip = [(0x14, [1]), (0x20, [0x7C00]), (0x40, [2]),
             tc(0, 0), v16(0, 0, 0), tc(8, 0), v16(0.2, 0, 0), tc(0, 8), v16(0, 0.5, 0), tc(8, 8), v16(0.2, 0.5, 0),
             (0x41, [])]
    dls = []
    for c in (quad, strip):
        align()
        off = len(body)
        b = pack_cmds(c)
        body += b
        dls.append((off, len(b)))
    align()
    dl_hdr = len(body)
    for off, size in dls:
        body += struct.pack("<II6i", off, size, 0, 0, 0, 0, 0, 0)
    mesh_hdr = len(body)
    body += struct.pack("<HHHH", 0, 0, 0, 1)
    # material
    mat_hdr = len(body)
    m = bytearray(b"mat_checker".ljust(64, b"\0"))
    m += struct.pack("<BBBBhhBB3B3B3BB", 0, 2, 31, 0, 0, 0, 1, 2, 31, 31, 31, 0, 0, 0, 0, 0, 0, 0)
    m += struct.pack("<IBBHIHHIiiHHiiHHBBH", 0, 0, 0, 0, 0, 0, 0, 0, 4096, 4096, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    assert len(m) == 132, len(m)
    body += m
    # nodes
    node_hdr = len(body)

    def node(name, parent, child, nxt, mcount, mid, pos):
        n = bytearray(name.encode().ljust(64, b"\0"))
        n += struct.pack("<hhhHIHH", parent, child, nxt, 0, 1, mcount, mid)
        n += struct.pack("<3i", 4096, 4096, 4096)
        n += struct.pack("<hhhH", 0, 0, 0, 0)
        n += struct.pack("<3i", *(fx(v) for v in pos))
        n += b"\0" * (240 - len(n))
        return n

    body += node("root", -1, 1, -1, 1, 0, (0, 0, 0))
    body += node("arm", 0, -1, -1, 1, 2, (0, 1, 0))
    nw = len(body)
    body += struct.pack("<ii", 0, 1)
    hdr = struct.pack("<IiIIIIIHBBIIHHIHHIIIIIHHIIIIIHH",
                      0, 4096, 0, 0, mat_hdr, dl_hdr, node_hdr, 2, 0, 0, nw, mesh_hdr, 1, 0, tex_hdr, 1, 0, pal_hdr,
                      0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 0, 2, 0)
    assert len(hdr) == 100, len(hdr)
    body[:100] = hdr
    with open(os.path.join(out_dir, "models", "TestThing_Model.bin"), "wb") as f:
        f.write(body)

    # animation: one node group rotating "arm" about Z over 8 frames
    a = bytearray(b"\0" * 24)
    scale_lut = len(a)
    a += struct.pack("<i", 4096)
    rot_lut = len(a)
    a += struct.pack("<9H", *[int(i * 65536 / 16) & 0xFFFF for i in range(8)], 0)
    trans_lut = len(a)
    a += struct.pack("<ii", 0, 4096)
    anim_off = len(a)
    for nname in ("root", "arm"):
        rotz = (8 if nname == "arm" else 1)
        a += struct.pack("<BBBB3H3H", 1, 1, 1, 0, 1, 1, 1, 0, 0, 0)
        a += struct.pack("<BBBB3H3H", 1, 1, 1, 0, 1, 1, rotz, 8, 8, 0 if nname == "arm" else 8)
        a += struct.pack("<BBBB3H3H", 1, 1, 1, 0, 1, 1, 1, 0, 1 if nname == "arm" else 0, 0)
    grp = len(a)
    a += struct.pack("<5I", 8, scale_lut, rot_lut, trans_lut, anim_off)
    ptrs = len(a)
    a += struct.pack("<I", grp)
    a[0:24] = struct.pack("<5IHH", ptrs, 0, 0, 0, 0, 1, 0)
    with open(os.path.join(out_dir, "models", "TestThing_Anim.bin"), "wb") as f:
        f.write(a)


if __name__ == "__main__":
    build(sys.argv[1])
