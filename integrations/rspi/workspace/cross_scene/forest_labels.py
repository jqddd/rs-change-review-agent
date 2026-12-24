from sample_data import *
def run(r):
    p=r["path"]
    url="https://huggingface.co/datasets/JimmyBrocko/JL1-CD-Trees/resolve/60a648583f839778ad32a51df232eb62c5b218ef/"+p
    dest=DATA/"forest"/p
    file=dest if dest.exists() else transfer(url,DATA/"forest/verified"/Path(p).name,r['size'])
    if "lfs" in r:assert sha(file)==r["lfs"]["oid"]
    else:assert hashlib.sha1(f"blob {r['size']}\0".encode()+file.read_bytes()).hexdigest()==r["oid"]
    if file!=dest and not dest.is_file():file.replace(dest)
rows=[v for v in get("forest") if re.fullmatch(r"images/test/label/test_\d+.png",v["path"])]
collect("JL1-labels",rows,run,2)
