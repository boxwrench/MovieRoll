"""Sharpness (Laplacian variance), motion and mean colour for every 2 seconds of a 24 fps clip: clip_stats.py clip.mp4"""
import sys,imageio.v3 as iio,numpy as np
s=[];m=[];c=[];p=None
for x in iio.imiter(sys.argv[1]):
    g=x.mean(2); l=g[1:-1,1:-1]*4-g[:-2,1:-1]-g[2:,1:-1]-g[1:-1,:-2]-g[1:-1,2:]
    s.append(l.var()); m.append(0 if p is None else abs(g-p).mean()); c.append(x.reshape(-1,3).mean(0)); p=g
n=48
for i in range(0,len(s)-1,n): print(f"{i/24:5.1f}s sharp {np.mean(s[i:i+n]):6.1f} motion {np.mean(m[i+(i==0):i+n]):5.2f} max {np.max(m[i:i+n]):5.2f} rgb {np.mean(c[i:i+n],0).round(0)}")
