"""Bind the two dated, co-observed laser scan epochs without estimating or changing their registration."""
from native_cases import *
sys.path.insert(0,str(D/"data_tools"))
import laspy,zlib
from scipy.spatial import cKDTree
def prepare():
    folder=D/"data/ice"
    with zipfile.ZipFile(folder/"dir") as z:
        ix=sorted(n for n in z.namelist() if re.fullmatch(r"module3/schneeferner/pointclouds/schneeferner_\d{6}_\d{6}\.laz",n))
        assert len(ix)==107
        files=[folder/Path(k).name for k in (ix[0],ix[-1])]
        for k,path in zip([ix[0],ix[-1]],files):
            assert zlib.crc32(path.read_bytes())==z.getinfo(k).CRC
    dates=[datetime.datetime.strptime(f.stem,"schneeferner_%y%m%d_%H%M%S").isoformat() for f in files]
    points=[laspy.read(p).xyz for p in files]
    raw=[len(a) for a in points]
    xyz=[np.unique(a,axis=0) for a in points]
    unique=[len(v) for v in xyz]
    # Verify two-way sample support in XY at the published spacing. This is a subset, not a frame transformation.
    def supported(a,b):
        dist=cKDTree(b[:,:2]).query(a[:,:2],k=1)[0]
        return a[dist<=.5]
    a,b=xyz
    a,b=supported(a,b),supported(b,a)
    assert max(len(a),len(b))<=200000 and min(len(a),len(b))>100
    assert len(a)==len(supported(a,b)) and len(b)==len(supported(b,a))
    frame=dict(type="local_cartesian",id="E-TRAINEE Schneeferner TLS common scan frame",unit="metre",
        vertical_reference="Z in the shared local scanner coordinate frame, not an absolute elevation")
    m=load(BASE/"multidomain/c2c.json")
    assert abs(m["policy"]["distance_threshold_m"]-.3)<1e-9
    src=dict(kind="public_research_example",paper="https://doi.org/10.1594/PANGAEA.941550",
        source="https://zenodo.org/records/10003575",files=[p.name for p in files],sha256=[sha(p) for p in files],
        metadata="https://3dgeo-heidelberg.github.io/etrainee_heidelberg_2024/module3/04_3d_timeseries_analysis/04_3d_timeseries_analysis.html",
        dates=dates,raw=raw,unique=unique,paired=[len(a),len(b)],population="Exact duplicate XYZ rows removed. Retain only directed XY support within 0.50 m (published spacing) in both directions. No vertical adjustment.",
        limits="Published average registration error 0.025 m, not a per-pair bound. Not a significance, volume or snow-depth estimate. Sampling alone may cause large 3D nearest-neighbour distances.")
    m.update(source=src,aligned=True,common_coverage_verified=True,registration_error_m=.025)
    key="&".join(dates)
    out=pack(code("cloud","test",key))
    for role,date,v in zip(["before","after"],dates,[a,b]):
        path=out/(role+".csv")
        np.savetxt(path,v,delimiter=",",fmt="%.5f",header="x,y,z",comments="")
        assert np.allclose(np.loadtxt(path,delimiter=",",skiprows=1),v,rtol=0,atol=1e-10)
        m[role]=dict(date=date[:10],coordinate_system=frame,path=str(path),format="xyz_csv")
    save(D/"protocol/cloud.json",[archive("cloud",key,m)])
    print(src["dates"],src["raw"],src["unique"],src["paired"])
if __name__=="__main__":prepare()
