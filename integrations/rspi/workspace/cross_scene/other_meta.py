from geo_sources import *
jobs={
"train3d":"https://3dgeo-heidelberg.github.io/etrainee_heidelberg_2024/module3/04_3d_timeseries_analysis/04_3d_timeseries_analysis.html",
"pc4d":"https://zenodo.org/api/records/18432391",
"crowns":"https://zenodo.org/api/records/7301868",
"camera":"https://www.neonscience.org/data-collection/imaging-spectrometer",
"massimal":"https://raw.githubusercontent.com/mh-skjelvareid/massimal-dataset/main/README.md",
"massimal_info":"https://raw.githubusercontent.com/mh-skjelvareid/massimal-dataset/main/docs/readme_uav_hyperspectral_imaging.md",
"en_dl":"https://geoservice.dlr.de/eoc/ogc/stac/v1/collections/ENMAP_HSI_L2A",
"en_web":"https://geoservice.dlr.de/web/datasets/enmap_l2_hsi",
"etrees":"https://api.github.com/repos/weecology/DeepTreeAttention/git/trees/main?recursive=1",
"av_public":"https://aviris.jpl.nasa.gov/dataportal/",
}
def work(k):
    p=transfer(jobs[k],G/(k+".txt"),retries=2)
    print(k,p.stat().st_size,flush=True)
collect("public sources",jobs,work,2)
