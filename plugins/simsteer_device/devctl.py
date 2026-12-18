"""devctl.py set mode period phase show_all | rect x y w h [show_w show_h] (1/10000) | stats | grab OUT.png | fps SECONDS"""
import ctypes, mmap, struct, sys, time
def ctl(): return mmap.mmap(-1, 72, "Local\\SimSteerDeviceCtl")
def stats(m): return dict(zip(("magic","mode","period","phase","show_all","frames","presents","exported","last_error","copy_us","measured","late"), struct.unpack("<12i", m[:48])))
c = sys.argv[1]
m = ctl()
if c == "set":
    v = [int(x) for x in sys.argv[2:6]]; m[4:4+4*len(v)] = struct.pack("<%di" % len(v), *v); print(stats(m))
elif c == "rect":
    v = [int(x) for x in sys.argv[2:8]]; m[48:48+4*len(v)] = struct.pack("<%di" % len(v), *v); print(struct.unpack("<6i", m[48:72]))
elif c == "stats": print(stats(m))
elif c == "fps":
    a = stats(m); t = time.time(); time.sleep(float(sys.argv[2])); b = stats(m); dt = time.time() - t
    print({k: round((b[k]-a[k])/dt, 1) for k in ("frames","presents","exported")}, "copy_us", b["copy_us"], "err", b["last_error"], "measured", b["measured"], "late", b["late"]-a["late"])
elif c == "grab":
    f = mmap.mmap(-1, 48 + 3840*2160*4, "Local\\SimSteerDeviceFrame")
    for _ in range(200):
        magic, w, h, stride, seq, fmt, qpc, sim_us, render_us = struct.unpack("<6i3q", f[:48])
        if seq and not seq & 1:
            data = f[48:48+stride*h]
            if struct.unpack("<i", f[16:20])[0] == seq: break
        time.sleep(0.01)
    import numpy as np, cv2
    img = np.frombuffer(data, np.uint8).reshape(h, stride//4, 4)[:, :w]
    if fmt in (28, 29, 27): img = img[:, :, [2, 1, 0, 3]]      # RGBA -> BGRA
    cv2.imwrite(sys.argv[2], img[:, :, :3]); print("saved", w, h, "fmt", fmt, "seq", seq)
