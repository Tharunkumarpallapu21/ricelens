import csv
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from dataset import CLASSES, FIELDS, validate
from vision import letterbox, masked_crop, grain_candidates
from decisions import predict_record, calibrate, report

def test_aspect_and_components():
    image=np.full((20,40,3),255,np.uint8)
    assert letterbox(image,40).shape==(40,40,3)
    assert not letterbox(image,40)[:10].any()
    mask=np.zeros((20,40),bool)
    mask[3:8,4:9]=True
    mask[12:17,28:33]=True
    assert len(grain_candidates(image,mask))==2
    assert masked_crop(image,np.zeros_like(mask)) is None

def test_decisions():
    assert predict_record(0,None,.01,.8)=="non_rice"
    assert predict_record(.1,[.2]*5,.01,.8)=="unknown"
    assert predict_record(.1,[.9,.025,.025,.025,.025],.01,.8)==CLASSES[0]
    with pytest.raises(ValueError): predict_record(.1,[float("nan")]*5,.01,.8)

def test_validation_thresholds_and_metrics():
    # Synthetic unit-test numbers only; no empirical model metrics.
    r=[{"label":CLASSES[0],"area":.2,"probs":[.96,.01,.01,.01,.01]},
       {"label":"unknown","area":.2,"probs":[.2]*5},
       {"label":"non_rice","area":.0,"probs":None}]
    thresholds=calibrate(r)
    assert report(r,*thresholds)["known_end_to_end_accuracy"]["rate"]==1
    r[2]["area"]=.9
    with pytest.raises(RuntimeError): calibrate(r)

def test_manifest_empty(tmp_path):
    path=tmp_path/"manifest.csv"
    path.write_text(",".join(FIELDS)+"\n")
    with pytest.raises(ValueError,match="No labelled data"): validate(tmp_path,path)

def test_manifest_group_leakage(tmp_path):
    # Generated dummy images test validation mechanics only, not training.
    rows=[]
    for i,split in enumerate(("train","val")):
        im=np.full((96,96,3),20+i,np.uint8)
        mask=np.zeros((96,96),np.uint8); mask[5:10,5:10]=255
        Image.fromarray(im).save(tmp_path/f"{i}.png")
        Image.fromarray(mask).save(tmp_path/f"{i}_mask.png")
        rows.append(dict(image=f"{i}.png",mask=f"{i}_mask.png",label=CLASSES[0],lot_id="same",session_id=split,device_id=split,split=split,source="test",license="test",unknown_variety=""))
    path=tmp_path/"manifest.csv"
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS); writer.writeheader();writer.writerows(rows)
    with pytest.raises(ValueError,match="Split leakage"): validate(tmp_path,path)

def test_intake_reviewed_partial(tmp_path):
    from intake import intake, INPUT_FIELDS
    src=tmp_path/"raw";src.mkdir()
    Image.fromarray(np.full((96,100,3),70,np.uint8)).save(src/"floor.png")
    sheet=src/"intake.csv"
    row=dict(image="floor.png",annotation="",annotation_format="empty",label="non_rice",
             lot_id="scene1",session_id="session1",device_id="device1",split="train",
             source="unit fixture",license="test",unknown_variety="",reviewed="yes")
    with sheet.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=INPUT_FIELDS);writer.writeheader();writer.writerow(row)
    output=tmp_path/"field"
    r=intake(src,sheet,output,allow_partial=True)
    assert r["images"]==1 and not r["complete_label_coverage"]
    assert (output/"manifest.csv").is_file()
    assert not np.asarray(Image.open(next((output/"masks").glob("*.png")))).any()
    with pytest.raises(FileExistsError): intake(src,sheet,output,True)
    with pytest.raises(ValueError): intake(src,sheet,tmp_path/"full",False)
    assert not (tmp_path/"full").exists()

def test_intake_yolo_and_invalid_masks(tmp_path):
    from intake import polygon_mask, make_mask
    p=tmp_path/"grain.txt";p.write_text("0 0.1 0.1 0.4 0.1 0.4 0.4 0.1 0.4")
    m=np.asarray(polygon_mask(p,(100,96)))
    assert set(np.unique(m))=={0,255}
    p.write_text("0 0.2 0.2 0.1 0.1")
    with pytest.raises(ValueError): polygon_mask(p,(100,96))
    with pytest.raises(ValueError): make_mask(tmp_path,{"annotation_format":"empty","annotation":"","label":"Basmati"},Image.new("RGB",(100,96)))

def test_archive_inventory(tmp_path):
    import zipfile
    from acquire import stage
    z=tmp_path/"publisher.zip"
    with zipfile.ZipFile(z,"w") as f:
        f.writestr("images/sample.jpg",b"fixture only")
        f.writestr("labels/sample.txt",b"annotation candidate")
        f.writestr("nested.zip",b"not auto-extracted")
    out=tmp_path/"staged"
    report=stage("zafar-trays",z,out)
    assert report["image_file_count"]==1
    assert report["annotation_candidate_count"]==1
    assert not report["field_split_eligible"]
    assert len(report["archive_sha256"])==64
    assert (out/"inventory.csv").is_file()
    with pytest.raises(FileExistsError): stage("zafar-trays",z,out)

def test_archive_traversal_and_hash(tmp_path):
    import zipfile
    from acquire import stage
    z=tmp_path/"bad.zip"
    with zipfile.ZipFile(z,"w") as f: f.writestr("../escape.txt","unsafe")
    with pytest.raises(ValueError,match="Unsafe"): stage("sethy-milled",z,tmp_path/"stage")
    assert not (tmp_path/"stage").exists()
    assert not (tmp_path/"escape.txt").exists()
    with pytest.raises(ValueError,match="SHA-256"): stage("sethy-milled",z,tmp_path/"stage",expected_sha256="0"*64)

def test_archive_7z_message(tmp_path):
    from acquire import stage, SOURCES
    assert "koklu-2021" in SOURCES
    fake7z = tmp_path / "Milled Rice Dataset.7z"
    fake7z.write_bytes(b"7z\xbc\xaf\x27\x1c" + b"\x00" * 16)
    with pytest.raises(ValueError, match="7-Zip"):
        stage("sethy-milled", fake7z, tmp_path / "out")
    assert not (tmp_path / "out").exists()

def test_under_accepts_str_root(tmp_path):
    from dataset import under
    f = tmp_path / "sample.txt"
    f.write_text("ok")
    assert under(str(tmp_path), "sample.txt") == f.resolve()


