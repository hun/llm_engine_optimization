#!/usr/bin/env python3
"""Write a minimal AMDGPU code object for the leo-kernel tests: an ELF with one .note section.

    tests/kernel-fixture.py OUT.amdgcn [--gfx gfx1201] [--spill]

The note carries the same MessagePack document clang writes (``amdhsa.kernels`` with VGPR,
LDS and spill fields per kernel), so the parser is tested without a compiler or a GPU. The
two kernels are one at 40 VGPRs and one at 200 with a spill when ``--spill`` is given.
"""
import argparse, struct, sys


def _head(small, big, n):
    return bytes([small | n]) if n < 16 else bytes([big]) + struct.pack(">H", n)


def mp(obj):
    """Encode the few types the metadata uses: maps, arrays, strings, ints."""
    if isinstance(obj, bool):
        return b"\xc3" if obj else b"\xc2"
    if isinstance(obj, int):
        if 0 <= obj < 128:
            return bytes([obj])                     # positive fixint
        if 0 <= obj < 256:
            return b"\xcc" + bytes([obj])            # uint8
        if 0 <= obj < 65536:
            return b"\xcd" + struct.pack(">H", obj)  # uint16
        return b"\xcf" + struct.pack(">Q", obj)      # uint64
    if isinstance(obj, str):
        b = obj.encode()
        return (bytes([0xA0 | len(b)]) if len(b) < 32 else b"\xd9" + bytes([len(b)])) + b
    if isinstance(obj, list):
        if len(obj) < 16:
            return bytes([0x90 | len(obj)]) + b"".join(mp(v) for v in obj)
        return b"\xdc" + struct.pack(">H", len(obj)) + b"".join(mp(v) for v in obj)
    if isinstance(obj, dict):
        head = _head(0x80, 0xDE, len(obj))
        return head + b"".join(mp(k) + mp(v) for k, v in obj.items())
    raise TypeError(type(obj))


def kernel(name, vgpr, lds, spill=0, private=0):
    # The metadata parser keys on the dotted field names, and needs one argument to find the kernel list.
    return {".name": name, ".args": [{".offset": 0, ".size": 8, ".value_kind": "global_buffer"}],
            ".vgpr_count": vgpr, ".sgpr_count": 30, ".vgpr_spill_count": spill,
            ".group_segment_fixed_size": lds, ".private_segment_fixed_size": private,
            ".wavefront_size": 32}


def elf(note, gfx):
    """ELF64 with a .shstrtab and a .note section, and no program headers."""
    shstr = b"\0.shstrtab\0.note\0"
    note_off, shstr_off = 64, 64 + len(note)
    shoff = shstr_off + len(shstr)
    sh = struct.pack("<IIQQQQIIQQ", 1, 3, 0, 0, shstr_off, len(shstr), 0, 0, 1, 0)  # .shstrtab
    sh += struct.pack("<IIQQQQIIQQ", 11, 7, 0, 0, note_off, len(note), 0, 0, 1, 0)  # .note
    ehdr = b"\x7fELF\x02\x01\x01\x40" + b"\0" * 8
    ehdr += struct.pack("<HHIQQQIHHHHHH", 3, 0xE0, 1, 0, 0, shoff, 0x40, 64, 0, 0, 64, 2, 1)
    out = ehdr + note + shstr + sh
    # leo-kernel reads the arch from the file when the metadata names none.
    return out + b"\0" * 8 + gfx.encode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--gfx", default="gfx1201")
    ap.add_argument("--spill", action="store_true", help="give the big kernel a spill, as a register-pressed build does")
    a = ap.parse_args()
    doc = {"amdhsa.target": f"amdgcn-amd-amdhsa--{a.gfx}",
           "amdhsa.kernels": [kernel("gemv_ok", 40, 0),
                              kernel("attn_big", 200, 8 * 1024, spill=12 if a.spill else 0)]}
    body = mp(doc)
    namesz, descsz = 7, len(body)
    note = struct.pack("<III", namesz, descsz, 0x20) + b"AMDGPU\0" + b"\0" * 1 + body
    note += b"\0" * (-len(note) % 4)
    open(a.out, "wb").write(elf(note, a.gfx))
    return 0


if __name__ == "__main__":
    sys.exit(main())
