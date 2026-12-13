"""
Read-only access to Metroid Prime Hunters' files, from any of:
  - the .nds ROM itself (its file name table and file allocation table are read directly)
  - a folder of files extracted from the ROM (any tool: ndstool, Tinke, DSLazy, NitroExplorer...)
  - a .zip of such a folder

Paths are given the way MphRead writes them ("models/Samus_pal_01_Tex.bin",
"_archives/Samus/Samus_lod0_Model.bin") and looked up case-insensitively, since the
game's own capitalisation is inconsistent and extraction tools/OSes treat case differently.

"_archives/<name>/<file>" is a file inside the archive "<name>.arc" (in the ROM's
"archives" folder). Archives are LZ10-compressed "SNDFILE" packs; they are opened on
demand. Archives that were already unpacked (MphRead's own "_archives" folder) work too.
"""
import os
import struct
import zipfile


class FileNotInGame(FileNotFoundError):
    pass


# --------------------------------------------------------------------------- compression / archives

def lz10_decompress(data):
    """Nintendo LZ77 type 0x10."""
    if data[0] != 0x10:
        raise ValueError("not LZ10 data")
    size = data[1] | (data[2] << 8) | (data[3] << 16)
    pos = 4
    if size == 0:
        size = struct.unpack_from("<I", data, 4)[0]
        pos = 8
    out = bytearray()
    n = len(data)
    while len(out) < size:
        if pos >= n:
            raise ValueError("LZ10 data truncated")
        flags = data[pos]
        pos += 1
        for bit in range(8):
            if len(out) >= size:
                break
            if flags & (0x80 >> bit):
                b1, b2 = data[pos], data[pos + 1]
                pos += 2
                length = (b1 >> 4) + 3
                disp = (((b1 & 0x0F) << 8) | b2) + 1
                start = len(out) - disp
                if disp >= length:
                    out += out[start:start + length]
                else:
                    for i in range(length):
                        out.append(out[start + i])
            else:
                out.append(data[pos])
                pos += 1
    return bytes(out)


def read_sndfile(data):
    """MPH archive: 'SNDFILE\\0', big-endian file count and total size, 64-byte entries."""
    if data[:7] != b"SNDFILE":
        raise ValueError("not an SNDFILE archive")
    count, total = struct.unpack_from(">II", data, 8)
    files = {}
    for i in range(count):
        off = 32 + 64 * i
        name = data[off:off + 32].split(b"\0", 1)[0].decode("ascii", "replace")
        start, _padded, size = struct.unpack_from(">III", data, off + 32)
        files[name] = data[start:start + size]
    return files


def open_archive_bytes(data):
    if data[:1] == b"\x10":
        data = lz10_decompress(data)
    return read_sndfile(data)


# --------------------------------------------------------------------------- sources

class _Source:
    """Maps lower-cased relative paths ('models/samus_model.bin') to a reader."""

    def __init__(self):
        self.index = {}      # lower path -> (display path, opaque key)

    def names(self):
        return [v[0] for v in self.index.values()]

    def read(self, key):
        raise NotImplementedError


class DirSource(_Source):
    def __init__(self, root):
        super().__init__()
        self.root = root
        for dirpath, _dirs, files in os.walk(root):
            for f in files:
                full = os.path.join(dirpath, f)
                rel = os.path.relpath(full, root).replace(os.sep, "/")
                self.index[rel.lower()] = (rel, full)

    def read(self, key):
        with open(key, "rb") as f:
            return f.read()


class ZipSource(_Source):
    def __init__(self, path):
        super().__init__()
        self.zip = zipfile.ZipFile(path)
        for info in self.zip.infolist():
            if not info.is_dir():
                self.index[info.filename.lower()] = (info.filename, info.filename)

    def read(self, key):
        return self.zip.read(key)


class NdsSource(_Source):
    def __init__(self, path):
        super().__init__()
        self.path = path
        with open(path, "rb") as f:
            head = f.read(0x200)
            self.game_code = head[0x0C:0x10].decode("ascii", "replace")
            self.title = head[0:12].split(b"\0")[0].decode("ascii", "replace")
            fnt_off, fnt_size, fat_off, fat_size = struct.unpack_from("<IIII", head, 0x40)
            f.seek(fnt_off)
            fnt = f.read(fnt_size)
            f.seek(fat_off)
            fat = f.read(fat_size)
        self.fat = [struct.unpack_from("<II", fat, i) for i in range(0, len(fat) - 7, 8)]

        def walk(dir_id, prefix):
            sub_off, first_id, _ = struct.unpack_from("<IHH", fnt, (dir_id & 0xFFF) * 8)
            pos, file_id = sub_off, first_id
            while True:
                t = fnt[pos]
                pos += 1
                if t == 0:
                    break
                name = fnt[pos:pos + (t & 0x7F)].decode("ascii", "replace")
                pos += t & 0x7F
                if t & 0x80:
                    sub_id = struct.unpack_from("<H", fnt, pos)[0]
                    pos += 2
                    walk(sub_id, prefix + name + "/")
                else:
                    rel = prefix + name
                    self.index[rel.lower()] = (rel, file_id)
                    file_id += 1

        walk(0xF000, "")

    def read(self, key):
        start, end = self.fat[key]
        with open(self.path, "rb") as f:
            f.seek(start)
            return f.read(end - start)


# --------------------------------------------------------------------------- game file system

class GameFiles:
    def __init__(self, path):
        if os.path.isdir(path):
            src = DirSource(path)
        elif zipfile.is_zipfile(path):
            src = ZipSource(path)
        else:
            src = NdsSource(path)
        self.src = src
        self.description = path
        # the game's root is the folder holding "models/" (extracted folders often have it under
        # data/ or root/, a zip may have a top-level folder)
        prefixes = {}
        for low in src.index:
            parts = low.split("/")
            for i, part in enumerate(parts[:-1]):
                if part in ("models", "archives", "_archives", "levels"):
                    pre = "/".join(parts[:i])
                    prefixes[pre] = prefixes.get(pre, 0) + 1
                    break
        self.prefix = max(prefixes, key=prefixes.get) if prefixes else ""
        self.files = {}           # lower relative path -> source key
        self.display = {}
        cut = len(self.prefix) + 1 if self.prefix else 0
        for low, (disp, key) in src.index.items():
            if self.prefix and not low.startswith(self.prefix + "/"):
                continue
            self.files[low[cut:]] = key
            self.display[low[cut:]] = disp[cut:]
        # packed archives by lower stem ("samus" -> key of archives/Samus.arc)
        self.arc_files = {}
        for low, key in self.files.items():
            if low.endswith(".arc"):
                stem = low.rsplit("/", 1)[-1][:-4]
                self.arc_files.setdefault(stem, key)
        self._archives = {}
        self.game_code = getattr(src, "game_code", None)

    def _archive(self, name):
        low = name.lower()
        if low not in self._archives:
            key = self.arc_files.get(low)
            if key is None:
                self._archives[low] = None
            else:
                files = open_archive_bytes(self.src.read(key))
                self._archives[low] = {k.lower(): (k, v) for k, v in files.items()}
        return self._archives[low]

    def exists(self, path):
        try:
            self.read(path)
            return True
        except FileNotInGame:
            return False

    def read(self, path):
        low = path.replace("\\", "/").lower().lstrip("/")
        key = self.files.get(low)
        if key is not None:
            return self.src.read(key)
        parts = low.split("/")
        if len(parts) == 3 and parts[0] == "_archives":
            arc = self._archive(parts[1])
            if arc is not None and parts[2] in arc:
                return arc[parts[2]][1]
        raise FileNotInGame(path)

    def list_archives(self):
        return sorted(self.arc_files)

    def archive_names(self, name):
        """Original-case names of the files in an archive."""
        arc = self._archive(name)
        return sorted(v[0] for v in arc.values()) if arc else []

    def all_paths(self):
        """Every file (original case), archives' contents included (as _archives/<arc>/<file>)."""
        out = [self.display[p] for p in self.files if not p.endswith(".arc")]
        have = {p.lower() for p in out}
        for stem in self.list_archives():
            disp_stem = self.display.get(self._arc_low_path(stem), stem).rsplit("/", 1)[-1][:-4]
            for f in self.archive_names(stem):
                p = f"_archives/{disp_stem}/{f}"
                if p.lower() not in have:
                    out.append(p)
                    have.add(p.lower())
        return out

    def _arc_low_path(self, stem):
        for low, key in self.files.items():
            if key == self.arc_files.get(stem) and low.endswith(".arc"):
                return low
        return stem
