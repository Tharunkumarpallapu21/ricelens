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
