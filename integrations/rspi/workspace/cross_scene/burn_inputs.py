"""Validate every author test tile, its HLS sensor/date and physical input grid."""
from native_cases import *
from algorithms.multidomain_common import raster
from scripts import evaluate_hls_burn_coverage as ref
import tarfile,shutil
def prepare():
    ref.DATA=D/"data/burn"
    ref.ARCHIVE=ref.DATA/"hls_burn_scars.tar.gz"
    assert sha(ref.ARCHIVE)==ref.ARCHIVE_SHA
    splits={}
    for split,digest in ref.SPLITS.items():
        path=ref.DATA/f"model-{split}.txt"
        assert sha(path)==digest
        splits[split]=set(path.read_text().splitlines())
    assert len(splits["test"])==120 and not (splits["test"]&(splits["train"]|splits["val"]))
    index=ref.DATA/"annotated-test-120/manifest.json"
    if not index.exists():ref.prepare(len(splits["test"]),index)
    contents=load(index)
    selected=contents["rows"]
    assert set(selected)==splits["test"] and contents["archive_sha256"]==ref.ARCHIVE_SHA
    tags=ref.DATA/"sensors.json"
    if not tags.exists():
        sensors={}
        for key,r in selected.items():
            name=r["image"]["member"]
            match=ref.MEMBER.search(name)
            assert match and match[1]==key and match[2]=="_merged"
            instrument=re.search(r"HLS\.(S30|L30)\.",name)
            assert instrument and key not in sensors,name
            sensors[key]="HLS."+instrument[1]
        assert set(sensors)==set(selected)
        save(tags,sensors)
    sensors=load(tags)
    rows=[]
    for key,entry in selected.items():
        t,day,_=key.split(".")
        date=datetime.datetime.strptime(day,"%Y%j").date()
        assert date.strftime("%Y%j")==day
        for r,s in entry.items():assert sha(s["path"])==s["sha256"]
        image,valid,grid=raster(Path(entry["image"]["path"]))
        label,seen,_=raster(Path(entry["label"]["path"]),reference=grid)
        assert image.shape==(6,512,512) and label.shape==(1,512,512)
        assert np.all(np.isin(label[0,seen],(-1,0,1,255))) and valid.any()
        assert np.min(image[:,valid])>=-.1 and np.max(image[:,valid])<=1.5
        target=np.where(seen&np.isin(label[0],[0,1]),label[0],255).astype("u1")
        assert ((target!=255)&valid).any()
        out=pack(code("hls","test",key));path=out/"input.tif"
        if not path.exists():shutil.copyfile(entry["image"]["path"],path)
        assert sha(path)==entry["image"]["sha256"]
        obs=load(BASE/"multidomain/prithvi_burn_real.json")
        obs["source"]=dict(kind="public_HLS_author_test",standalone_single_observation=True)
        obs["observation"].update(date=date.isoformat(),path=str(path),sensor=sensors[key],valid_mask=validfile(out/"valid.tif",valid,grid))
        row=archive("hls",key,obs,target)
        from algorithms.prithvi_burn.inference import prepare_inputs
        _,_,_,_,normal,checked=prepare_inputs(row["paths"]["manifest"])[:6]
        assert normal.shape==image.shape and np.array_equal(checked,valid)
        row["parent"]=t;rows.append(row)
    save(D/"protocol/hls.json",rows)
    save(D/"protocol/hls-sampling.json",dict(archive=ref.ARCHIVE_SHA,archive_index=sha(index),split_pins=ref.SPLITS,
        n=len(rows),tiles=len({r["parent"] for r in rows}),tile_ids_also_in_training=contents["evaluated_tile_ids_in_training"]))
    print("HLS labelled single observations",len(rows))
if __name__=="__main__":prepare()
