from geo_sources import *
from urllib.parse import urlencode
jobs={
"max_index":"https://maxar-opendata.s3.amazonaws.com/?"+urlencode({"list-type":2,"prefix":"events/Kahramanmaras-turkey-earthquake-23/ard/","delimiter":"/","max-keys":120}),
"max_events":"https://maxar-opendata.s3.amazonaws.com/?"+urlencode({"list-type":2,"prefix":"events/","delimiter":"/","max-keys":180}),
"max_turkey":"https://maxar-opendata.s3.amazonaws.com/?"+urlencode({"list-type":2,"prefix":"events/turkey-earthquake-23/","delimiter":"/","max-keys":90}),
"max_open":"https://api.github.com/repos/opengeos/maxar-open-data/git/trees/master?recursive=1",
"hsi_zenodo":"https://zenodo.org/api/records/19845011",
"urban":"https://raw.githubusercontent.com/zhanwenxiao/UrbanSCD/main/README.md",
"hyperspec":"https://huggingface.co/api/datasets?search=hyperspectral&limit=60",
"enmap":"https://huggingface.co/api/datasets?search=enmap&limit=35",
"neon_hf":"https://huggingface.co/api/datasets?search=neon%20hyperspectral&limit=35",
"emit":"https://huggingface.co/api/datasets?search=emit%20hyperspectral&limit=35",
"aviris":"https://huggingface.co/api/datasets?search=aviris&limit=35",
}
def job(k):
    p=transfer(jobs[k],G/(k+".txt"),retries=2)
    print(k,p.stat().st_size,flush=True)
if __name__=="__main__":
    collect("open programs",jobs,job,2)
