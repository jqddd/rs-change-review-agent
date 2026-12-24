from fetch_public import *
env=D/"planner"
info=transfer("https://pypi.org/pypi/mlx-metal/0.33.0/json",env/"metal-release.json")
records=json.loads(info.read_text())["urls"]
f=next(x for x in records if x['filename']=="mlx_metal-0.33.0-py3-none-macosx_27_0_arm64.whl")
if not f["url"].startswith("https://files.pythonhosted.org/packages/"):raise ValueError("source")
print(f["size"],f["digests"]["sha256"],flush=True)
whole(f['url'],env/f["filename"],f["size"],f["digests"]["sha256"],workers=2,step=1048576)
