from geo_sources import *
o=json.loads((G/'max_open.txt').read_text())
assert o['sha']=='9bf36264681eca94d7c88f378f4f3c8f6a1a3461'
e=next(e for e in o["tree"] if e['path'].endswith("Kahramanmaras-turkey-earthquake-23.tsv"))
u="https://raw.githubusercontent.com/opengeos/maxar-open-data/"+o["sha"]+"/"+e["path"]
t=transfer(u,G/"turkey.tsv",e["size"])
assert hashlib.sha1(f'blob {e["size"]}\0'.encode()+t.read_bytes()).hexdigest()==e["sha"]
print(t.stat().st_size)
