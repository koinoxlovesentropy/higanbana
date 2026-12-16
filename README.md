# higanbana

A red spider lily made of about a million points. Python, pygame-ce and numpy, no 3D engine.

<img src="preview.jpg" width="320" alt="higanbana">

Words in 47 languages flow into a bud, the flower opens, a sphere of text saying
"until we meet again" falls into it and the whole field blooms.

Spider lily flowers and leaves never meet: the leaves only come out after the flower
is gone. In Japanese flower language one of its meanings is "looking forward to the
day we meet again".

## Run

```
pip install -r requirements.txt
python higanbana.py                         # live preview, space restarts, esc quits
python higanbana.py --snap 2,9,14           # save frames as PNG to ./snaps
python higanbana.py --video higanbana.mp4   # render the full 16 s video (needs ffmpeg)
```

Windows only for now, since fonts are loaded from `C:\Windows\Fonts`.
The music in the Instagram version isn't part of this.

## How it works

Every part of the flower (petals, stamens, stem, the text sphere) is rebuilt each frame
from parametric curves and sampled as points. Each point's brightness is its surface area
times (f/z)², with a cap, so surfaces look solid from far away and you can see single
fibers up close. Points are added on top of each other, then a cheap bloom pass makes
the bright parts glow.
