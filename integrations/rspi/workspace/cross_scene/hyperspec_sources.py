from extra_fetch import *
from urllib.parse import urlencode
def crowns():
    zd=directory("tree")
    for role in ("test","train"):
        path=next(name for name in zd.index if name.endswith("/"+role+".csv") and not name.startswith("__"))
        zd.read(path,DATA/"tree"/(role+".csv"))
def product(k):
    obj=json.loads((G/(k+".txt")).read_text())
    record=obj["features"][-1]
    url=record['assets']['metadata']['href']
    assert url.startswith("https://download.geoservice.dlr.de/ENMAP/files/")
    p=transfer(url,G/(k+".xml"),retries=1)
    t=p.read_text()[:200].lower()
    print(k,p.stat().st_size,"xml" in t and "html" not in t)
def more(k):
    links={"av_files":"https://docs.google.com/spreadsheets/d/1Mu3lJDsQK2p5UljOMbwrsGUmHL5uQHofwhERIC_esAw/export?format=csv",
       "av_readme":"https://aviris.jpl.nasa.gov/dataportal/20170911_AV_Download.readme",
       "massimal_public":"https://archive.sigma2.no/dataset/112BFC8E-B90D-4DC8-ABE6-BF3E3B14B663",
       "massimal_data":"https://archive.sigma2.no/api/datasets/112BFC8E-B90D-4DC8-ABE6-BF3E3B14B663",
       "av_2015":"https://aviris.jpl.nasa.gov/arcgis/AVIRIS_2015.kml",
       "bay":"https://ssd.mathworks.com/supportfiles/image/data/bayArea_dataset.zip"}
    path=transfer(links[k],G/(k+".txt"),retries=2)
    print(k,path.stat().st_size,flush=True)
def job(k):
    if k=="tree":crowns()
    elif k.startswith("en_"):product(k)
    else:more(k)
if __name__=="__main__":collect("open reflectance search",sys.argv[1:],job,2)
