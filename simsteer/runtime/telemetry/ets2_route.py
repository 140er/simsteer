"""The active GPS route of ETS2, read from the running game's memory.

The SCS telemetry SDK only gives the distance to the destination. The game
itself keeps the route as a list of map nodes; this reads that list from
outside the game with ReadProcessMemory. Nothing is installed in the game
and nothing is written to it, so a wrong read fails here, never there.

Where things are: the byte patterns and structure layouts below come from
ts-extra-utilities by Dario Wouters and the ETS2LA plugin (both MIT
licensed), written for ETS2 1.60 to 1.62. A game update can move them.
Every read is checked and a route that fails a check is not used.
See docs/NAVIGATE.md.
"""

from __future__ import annotations

import math
import re
import struct
import sys
import threading
import time
from collections.abc import Callable

from simsteer.core.route import LINK_PREFAB, RouteNode

PROCESS_NAMES = ("eurotrucks2.exe", "amtrucks.exe")

# `mov rax, [rip+base_ctrl]`: the game's controller object.
PATTERN_BASE_CTRL = "48 8b ? ? ? ? ? 48 8b ? 48 8b ? 48 8b 80"
# `lea rcx, [rax+gps_manager]`: where the GPS manager sits in it.
PATTERN_GPS_MANAGER = "48 8d 88 ? ? ? ? 48 85 c9 74 ? 48 8b 01 48 8d 54"

OFF_ROUTE_TASK = 0x28          # gps_manager -> route_task*
OFF_PHYSICAL_ITEMS = 0x50      # route_task -> array of physical_route_item
ARRAY_DATA, ARRAY_SIZE = 0x08, 0x10
ITEM_SIZE = 0x20               # physical_route_item
ITEM_NODE, ITEM_TOTAL_DISTANCE = 0x00, 0x14
NODE_SIZE = 0x38
NODE_COORDS, NODE_ROTATION = 0x00, 0x10
NODE_BACKWARD, NODE_FORWARD, NODE_UID = 0x20, 0x28, 0x30
KDOP_ITEM_TYPE = 0x0A
PREFAB_NODES = 0x0              # filled in from the game, see _prefab_nodes
COORD_SCALE = 1.0 / 256.0      # node coordinates are 24.8 fixed point

MAX_ROUTE_ITEMS = 6000
POLL_S = 0.5


def compile_pattern(pattern: str) -> re.Pattern[bytes]:
    return re.compile(b"".join(b"." if p == "?" else re.escape(bytes([int(p, 16)]))
                               for p in pattern.split()), re.DOTALL)


def node_direction(w: float, x: float, y: float, z: float) -> tuple[float, float]:
    """A node's forward direction on the ground: its rotation applied to
    the game's forward axis (0, 0, -1)."""
    dx = -2.0 * (x * z + w * y)
    dz = -(1.0 - 2.0 * (x * x + y * y))
    n = math.hypot(dx, dz)
    return (dx / n, dz / n) if n > 1e-6 else (0.0, -1.0)


class RouteReadError(Exception):
    pass


class ProcessMemory:
    """Read-only view of another process (Windows)."""

    def __init__(self, pid: int) -> None:
        import ctypes
        from ctypes import wintypes
        self._ct = ctypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.ReadProcessMemory.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p,
                                          ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        self._k32 = k32
        # PROCESS_VM_READ | PROCESS_QUERY_INFORMATION: read only.
        self._handle = k32.OpenProcess(0x0010 | 0x0400, False, pid)
        if not self._handle:
            raise RouteReadError(f"cannot open the game process ({ctypes.get_last_error()})")
        self.pid = pid
        self.base, self.size = self._main_module()

    def _main_module(self) -> tuple[int, int]:
        ctypes = self._ct
        from ctypes import wintypes

        class MODULEINFO(ctypes.Structure):
            _fields_ = [("lpBaseOfDll", ctypes.c_void_p), ("SizeOfImage", wintypes.DWORD),
                        ("EntryPoint", ctypes.c_void_p)]

        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.EnumProcessModules.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_void_p),
                                             wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
        psapi.GetModuleInformation.argtypes = [wintypes.HANDLE, ctypes.c_void_p,
                                               ctypes.POINTER(MODULEINFO), wintypes.DWORD]
        module = ctypes.c_void_p()
        needed = wintypes.DWORD()
        # The first module is the executable itself.
        if not psapi.EnumProcessModules(self._handle, ctypes.byref(module),
                                        ctypes.sizeof(module), ctypes.byref(needed)):
            raise RouteReadError("cannot list the game's modules")
        info = MODULEINFO()
        if not psapi.GetModuleInformation(self._handle, module, ctypes.byref(info),
                                          ctypes.sizeof(info)):
            raise RouteReadError("cannot size the game's executable")
        return int(info.lpBaseOfDll), int(info.SizeOfImage)

    def alive(self) -> bool:
        from ctypes import wintypes
        code = wintypes.DWORD()
        return bool(self._k32.GetExitCodeProcess(self._handle, self._ct.byref(code))
                    and code.value == 259)       # STILL_ACTIVE

    def read(self, address: int, size: int) -> bytes | None:
        buf = self._ct.create_string_buffer(size)
        got = self._ct.c_size_t()
        if not self._k32.ReadProcessMemory(self._handle, self._ct.c_void_p(address), buf, size,
                                           self._ct.byref(got)) or got.value != size:
            return None
        return buf.raw

    def close(self) -> None:
        if self._handle:
            self._k32.CloseHandle(self._handle)
            self._handle = None


def find_game_pid() -> int | None:
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                    ("th32ProcessID", wintypes.DWORD), ("th32DefaultHeapID", ctypes.c_size_t),
                    ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                    ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", wintypes.LONG),
                    ("dwFlags", wintypes.DWORD), ("szExeFile", wintypes.WCHAR * 260)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    snap = k32.CreateToolhelp32Snapshot(0x2, 0)
    if snap is None or snap == wintypes.HANDLE(-1).value:
        return None
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        ok = k32.Process32FirstW(snap, ctypes.byref(entry))
        while ok:
            if entry.szExeFile.lower() in PROCESS_NAMES:
                return int(entry.th32ProcessID)
            ok = k32.Process32NextW(snap, ctypes.byref(entry))
    finally:
        k32.CloseHandle(snap)
    return None


class RouteReader:
    """Reads the route through any object with `base`, `size` and
    `read(address, size)`: the game process, or a recorded image in tests."""

    def __init__(self, memory) -> None:
        self.mem = memory
        self._base_ctrl_at = 0     # address of the pointer to base_ctrl
        self._gps_offset = 0

    def _need(self, address: int, size: int) -> bytes:
        data = self.mem.read(address, size)
        if data is None:
            raise RouteReadError(f"unreadable memory at {address:#x}")
        return data

    def _ptr(self, address: int) -> int:
        return struct.unpack("<Q", self._need(address, 8))[0]

    def resolve(self) -> None:
        """Find the controller pointer and the GPS manager's place in it."""
        base_ctrl = compile_pattern(PATTERN_BASE_CTRL)
        gps = compile_pattern(PATTERN_GPS_MANAGER)
        chunk, overlap = 1 << 20, 64
        at = self.mem.base
        end = self.mem.base + self.mem.size
        while at < end and not (self._base_ctrl_at and self._gps_offset):
            data = self.mem.read(at, min(chunk + overlap, end - at))
            if data is None:
                # Not every page of the image is readable: go page by page.
                data = b"".join(self.mem.read(p, 4096) or b"\0" * 4096
                                for p in range(at, min(at + chunk, end), 4096))
            if not self._base_ctrl_at and (m := base_ctrl.search(data)):
                where = at + m.start()
                rel = struct.unpack_from("<i", data, m.start() + 3)[0]
                self._base_ctrl_at = where + 3 + 4 + rel
            if not self._gps_offset and (m := gps.search(data)):
                self._gps_offset = struct.unpack_from("<I", data, m.start() + 3)[0]
            at += chunk
        if not (self._base_ctrl_at and self._gps_offset):
            raise RouteReadError("this game version is not supported (patterns not found)")

    def _controller_class(self, ctrl: int) -> str | None:
        """Name of the controller's class: "game_ctrl" while driving. Read
        from its type descriptor; None when that cannot be followed."""
        try:
            getter = self._ptr(self._ptr(ctrl) + 5 * 8)       # get_unit_descriptor()
            code = self._need(getter, 8)
            if code[:3] != b"\x48\x8d\x05":                   # lea rax, [rip+descriptor]
                return None
            descriptor = getter + 7 + struct.unpack_from("<i", code, 3)[0]
            name = self._need(self._ptr(self._ptr(descriptor)), 32)
            return name.split(b"\0", 1)[0].decode("ascii", "replace")
        except RouteReadError:
            return None

    def route_array(self) -> tuple[int, int] | None:
        """(address, count) of the route items; None when no route is set
        or the player is not in the driving world."""
        if not self._base_ctrl_at:
            self.resolve()
        ctrl = self._ptr(self._base_ctrl_at)
        if not ctrl or self._controller_class(ctrl) not in ("game_ctrl", None):
            return None
        task = self._ptr(ctrl + self._gps_offset + OFF_ROUTE_TASK)
        if not task:
            return None
        head = self._need(task + OFF_PHYSICAL_ITEMS, 0x18)
        data, count = struct.unpack_from("<QQ", head, ARRAY_DATA)
        if not data or count < 2:
            return None
        if count > MAX_ROUTE_ITEMS:
            raise RouteReadError(f"route of {count} items is not plausible")
        return data, int(count)

    def _item_type(self, item: int, cache: dict[int, int]) -> int:
        if item not in cache:
            cache[item] = self._need(item + KDOP_ITEM_TYPE, 1)[0] if item else 0
        return cache[item]

    def read_nodes(self, data: int, count: int) -> list[RouteNode]:
        items = self._need(data, count * ITEM_SIZE)
        raw = []
        for i in range(count):
            node_at = struct.unpack_from("<Q", items, i * ITEM_SIZE + ITEM_NODE)[0]
            total = struct.unpack_from("<f", items, i * ITEM_SIZE + ITEM_TOTAL_DISTANCE)[0]
            node = self._need(node_at, NODE_SIZE)
            cx, _, cz = struct.unpack_from("<3i", node, NODE_COORDS)
            w, qx, qy, qz = struct.unpack_from("<4f", node, NODE_ROTATION)
            back, fwd, uid = struct.unpack_from("<3Q", node, NODE_BACKWARD)
            if not (math.isfinite(total) and 0.0 <= total < 1e7
                    and abs(w * w + qx * qx + qy * qy + qz * qz - 1.0) < 0.05):
                raise RouteReadError(f"route item {i} is not plausible")
            raw.append((node_at, cx * COORD_SCALE, cz * COORD_SCALE,
                        node_direction(w, qx, qy, qz), total, back, fwd, uid))
        # The distance to the end has to fall along the route.
        if any(b[4] > a[4] + 1.0 for a, b in zip(raw, raw[1:])):
            raise RouteReadError("route distances do not fall toward the end")

        types: dict[int, int] = {}
        nodes = []
        along = True
        for i, (node_at, x, z, (dx, dz), total, back, fwd, uid) in enumerate(raw):
            link = 0
            branches: tuple = ()
            if i + 1 < count:
                # The piece both nodes touch is the one driven between them.
                # Leaving through a node's forward piece is travel along it.
                shared = {raw[i + 1][5], raw[i + 1][6]} - {0}
                if fwd in shared:
                    piece, along = fwd, True
                elif back in shared:
                    piece, along = back, False
                else:
                    piece = 0
                    chord = (raw[i + 1][1] - x) * dx + (raw[i + 1][2] - z) * dz
                    along = chord >= 0.0
                link = self._item_type(piece, types)
                if link == LINK_PREFAB:
                    branches = self._prefab_nodes(piece, {node_at, raw[i + 1][0]})
            else:
                # The last node keeps the sense of the piece before it.
                along = (back in {raw[i - 1][5], raw[i - 1][6]}) if i else True
            sign = 1.0 if along else -1.0
            nodes.append(RouteNode(x, z, sign * dx, sign * dz, total, uid, link, branches))
        return nodes

    def _prefab_nodes(self, prefab: int, skip: set[int]) -> tuple:
        """The prefab's other nodes, each with its direction pointing out."""
        if not PREFAB_NODES:
            return ()
        head = self.mem.read(prefab + PREFAB_NODES, 0x18)
        if head is None:
            return ()
        data, count = struct.unpack_from("<QQ", head, ARRAY_DATA)
        if not data or not 2 <= count <= 16:
            return ()
        pointers = self.mem.read(data, count * 8)
        if pointers is None:
            return ()
        out = []
        for (node_at,) in struct.iter_unpack("<Q", pointers):
            if node_at in skip:
                continue
            node = self.mem.read(node_at, NODE_SIZE)
            if node is None:
                continue
            cx, _, cz = struct.unpack_from("<3i", node, NODE_COORDS)
            dx, dz = node_direction(*struct.unpack_from("<4f", node, NODE_ROTATION))
            back, fwd = struct.unpack_from("<2Q", node, NODE_BACKWARD)
            # A node points from its backward piece to its forward piece.
            sign = 1.0 if back == prefab else -1.0
            out.append((cx * COORD_SCALE, cz * COORD_SCALE, sign * dx, sign * dz))
        return tuple(out)


class Ets2Route:
    """Keeps the latest route in the background. `nodes` is None while
    there is no usable route; `status` says why."""

    def __init__(self, open_memory: Callable[[], ProcessMemory | None] | None = None) -> None:
        self._open = open_memory or self._open_game
        self._lock = threading.Lock()
        self._nodes: tuple[RouteNode, ...] | None = None
        self._generation = 0
        self.status = "starting"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @staticmethod
    def _open_game() -> ProcessMemory | None:
        pid = find_game_pid()
        return ProcessMemory(pid) if pid is not None else None

    def start(self) -> None:
        if self._thread is None and sys.platform == "win32":
            self._thread = threading.Thread(target=self._run, name="ets2-route", daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._stop.set()

    @property
    def route(self) -> tuple[int, tuple[RouteNode, ...] | None]:
        """(generation, nodes): the generation changes with every new route."""
        with self._lock:
            return self._generation, self._nodes

    def _publish(self, nodes: tuple[RouteNode, ...] | None, status: str) -> None:
        with self._lock:
            if nodes != self._nodes:
                self._generation += 1
                self._nodes = nodes
            self.status = status

    def _run(self) -> None:
        memory: ProcessMemory | None = None
        reader: RouteReader | None = None
        seen: tuple | None = None
        while not self._stop.wait(POLL_S):
            try:
                if memory is None or not memory.alive():
                    if memory is not None:
                        memory.close()
                    memory, reader, seen = self._open(), None, None
                    if memory is None:
                        self._publish(None, "game not running")
                        continue
                    reader = RouteReader(memory)
                where = reader.route_array()
                if where is None:
                    seen = None
                    self._publish(None, "no route set")
                    continue
                # The game rebuilds the list when the route changes and
                # shortens it as nodes are passed: both need a new read.
                mark = where + (memory.read(where[0], ITEM_SIZE),)
                if mark == seen:
                    continue
                nodes = reader.read_nodes(*where)
                if reader.route_array() != where:
                    continue                  # changed under the read: next poll
                seen = mark
                self._publish(tuple(nodes), "ok")
            except RouteReadError as e:
                seen = None
                self._publish(None, f"route unavailable: {e}")
                self._stop.wait(5.0)
            except OSError as e:
                memory = None
                self._publish(None, f"route unavailable: {e}")
                self._stop.wait(5.0)
        if memory is not None:
            memory.close()
