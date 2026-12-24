from geo_sources import *
s=(G/"massimal_public.txt").read_text()
files=set(re.findall(r'https://data.archive.sigma2.no/dataset/6b1f3cf3-6f88-4d6c-a5dc-79f03d6d51b3/download/[\w.]+\.(?:csv|json)',s))
def getfile(url):
    f=G/("mm_"+Path(url).name)
    transfer(url,f,retries=2)
    print(f.name,f.stat().st_size,flush=True)
collect("MASSIMAL catalog",list(files),getfile,2)
