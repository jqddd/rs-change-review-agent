from geo_sources import *
from urllib.parse import urlencode
base="https://geoservice.dlr.de/eoc/ogc/stac/v1/collections/ENMAP_HSI_L2A/items?"
jobs={
"snow_bundle":"https://zenodo.org/api/records/10003574",
"massimal_zen":"https://zenodo.org/api/records/15111721",
"massimal_no":"https://api.datacite.org/dois/10.11582/2025.00041",
"en_rome":base+urlencode({"bbox":"12.41,41.87,12.42,41.88","limit":"4"}),
"en_munich":base+urlencode({"bbox":"11.565,48.13,11.570,48.14","limit":"4"}),
"en_sf":base+urlencode({"bbox":"-122.43,37.78,-122.42,37.79","limit":"4"}),
"crown_code":"https://api.github.com/repos/weecology/DeepTreeAttention/git/trees/master?recursive=1",
}
def one(k):
    p=transfer(jobs[k],G/(k+".txt"),retries=2)
    print(k,p.stat().st_size,flush=True)
def ztails():
    for k,file,record in [("pc4d","usage_data.zip","18432391"),("crowns","OSBS.zip","7301868")]:
        lst=json.loads((G/(k+".txt")).read_text())["files"]
        f=next(r for r in lst if r["key"]==file)
        url=f["links"]["self"]
        if not url.startswith("https://zenodo.org/"):raise ValueError(url)
        s=f["size"]
        p=transfer(url,G/(k+".bin"),s,s-2**20,s-1)
        with zipfile.ZipFile(p) as z:print(k,len(z.namelist()),z.namelist()[:3],flush=True)
try:collect("satellite and lidar",jobs,one,3)
finally:ztails()
