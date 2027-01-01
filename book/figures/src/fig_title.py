"""Picture of the title page: the accelerometer in perspective."""
from bookstyle import FULL, plt, save
from mems_sim import devices, plot, process

pdk = process.load("surface_poly")
d = devices.Accelerometer(pads=False)
fig = plt.figure(figsize=(FULL, 3.1))
ax = fig.add_axes([-.1, -.15, 1.2, 1.3], projection="3d")
plot.solid3d(ax, d.solid(pdk), films=["poly0", "poly1"], z_scale=4, h=25, view=(38, -52), zoom=1.12)
ax.axis("off")
if ax.get_legend():
    ax.get_legend().remove()
for q in ax.collections:
    q.set_rasterized(True)
save(fig, "title")
