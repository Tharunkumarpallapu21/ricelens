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

def test_background_augmentation_and_diagnostics():
    from augment import composite_foreground, mask_out_foreground, mask_out_background
    rng = np.random.default_rng(7)
    fg = np.zeros((100, 100, 3), dtype=np.uint8)
    mask = np.zeros((100, 100), dtype=np.uint8)
    fg[30:70, 42:58] = (235, 225, 200)
    mask[30:70, 42:58] = 255
    bg = np.full((120, 120, 3), (40, 110, 60), dtype=np.uint8)
    comp, cmask = composite_foreground(fg, mask, bg, rng, output_size=128)
    assert comp.shape == (128, 128, 3) and comp.dtype == np.uint8
    assert cmask.shape == (128, 128) and set(np.unique(cmask)).issubset({0, 255})
    assert cmask.any()
    # Empty mask stays empty (non-rice)
    _, emask = composite_foreground(fg, np.zeros_like(mask), bg, rng, output_size=128)
    assert not emask.any()
    # Diagnostic transforms
    fg_only = mask_out_background(comp, cmask)
    assert not fg_only[cmask == 0].any()
    assert fg_only[cmask > 0].any()
    bg_only = mask_out_foreground(comp, cmask, fill_mode="zero")
    assert not bg_only[cmask > 0].any()

def test_background_pool_split_disjoint_and_dedup():
    from augment import split_background_pool
    dup = np.full((16, 16, 3), 10, dtype=np.uint8)
    items = [dup, dup.copy(), *(np.full((16, 16, 3), 20 + i, dtype=np.uint8) for i in range(10))]
    pools = split_background_pool(items, seed=42)
    hashes = {s: {a.tobytes() for a in arrs} for s, arrs in pools.items()}
    assert sum(len(v) for v in hashes.values()) == 11  # duplicate removed
    assert not (hashes["train"] & hashes["val"])
    assert not (hashes["train"] & hashes["test"])
    assert not (hashes["val"] & hashes["test"])

def test_four_decision_states_and_joint_calibration_regression():
    from decisions import LOW_CONFIDENCE, outcome_category, evaluate_constraints
    assert predict_record(0.2, None, 0.05, 0.7) == LOW_CONFIDENCE
    assert predict_record(0.2, [0.9, 0.025, 0.025, 0.025, 0.025], 0.05, 0.7, usable=False) == LOW_CONFIDENCE
    assert predict_record(0.2, [0.9, 0.025, 0.025, 0.025, 0.025], 0.05, 0.7, quality_score=0.1, min_quality=0.5) == LOW_CONFIDENCE
    assert predict_record(0.2, [0.55, 0.45, 0.0, 0.0, 0.0], 0.05, 0.5, margin_threshold=0.2) == LOW_CONFIDENCE
    assert outcome_category(CLASSES[0]) == "known_rice"
    assert outcome_category("unknown") == "unknown_rice"
    assert outcome_category("non_rice") == "non_rice"
    assert outcome_category(LOW_CONFIDENCE) == "low_confidence"

    # Regression for commit 5d93ede failure: unknown rice dropped as non_rice by Stage 1
    broken_stage1 = [
        {"label": CLASSES[0], "area": 0.15, "probs": [0.96, 0.01, 0.01, 0.01, 0.01]},
        {"label": "unknown", "area": 0.0, "probs": None},
        {"label": "non_rice", "area": 0.0, "probs": None},
    ]
    ev = evaluate_constraints(broken_stage1, 0.05, 0.5)
    assert not ev["satisfied"]
    assert ev["unknown_as_non_rice"] == 1.0
    assert ev["unknown_correct_rej"] == 0.0
    with pytest.raises(RuntimeError, match="unknown_rej"):
        calibrate(broken_stage1)

    # Low coverage / high unknown-overlap must fail closed
    low_cov = [
        {"label": CLASSES[0], "area": 0.2, "probs": [0.55, 0.1125, 0.1125, 0.1125, 0.1125]},
        {"label": "unknown", "area": 0.2, "probs": [0.75, 0.0625, 0.0625, 0.0625, 0.0625]},
        {"label": "non_rice", "area": 0.0, "probs": None},
    ]
    with pytest.raises(RuntimeError, match="Do not deploy"):
        calibrate(low_cov, min_known_accuracy=0.9, min_coverage=0.9, min_unknown_reject=0.9)
    # Valid joint operating point reports unknown_rejected_as_non_rice=0 and low_confidence_rate
    good = [
        {"label": CLASSES[0], "area": 0.2, "probs": [0.96, 0.01, 0.01, 0.01, 0.01]},
        {"label": "unknown", "area": 0.2, "probs": [0.2] * 5},
        {"label": "non_rice", "area": 0.0, "probs": None},
    ]
    thr = calibrate(good)
    rep = report(good, *thr)
    assert rep["unknown_rejected_as_non_rice"]["rate"] == 0.0
    assert rep["unknown_correct_rejection"]["rate"] == 1.0
    assert rep["low_confidence_rate"]["rate"] == 0.0

def test_field_readiness_detects_bg_shortcut_and_near_dup(tmp_path):
    from check_field_readiness import audit_dataset
    rows = []
    # Known rice on dark background (0), non_rice on bright background (220) -> shortcut!
    specs = [
        ("train", CLASSES[0], 5, True),
        ("val", CLASSES[0], 5, True),
        ("val", "unknown", 200, True),
        ("val", "non_rice", 220, False),
    ]
    for i, (split, lbl, bg_val, has_fg) in enumerate(specs):
        im = np.full((96, 96, 3), bg_val, dtype=np.uint8)
        mask = np.zeros((96, 96), dtype=np.uint8)
        if has_fg:
            im[30:60, 30:60] = 240
            mask[30:60, 30:60] = 255
        # Make pixels slightly different to bypass exact SHA-256 while keeping dHash identical
        im[0, 0, 0] = (im[0, 0, 0] + i) % 256
        Image.fromarray(im).save(tmp_path / f"{i}.png")
        Image.fromarray(mask).save(tmp_path / f"{i}_m.png")
        rows.append(dict(
            image=f"{i}.png", mask=f"{i}_m.png", label=lbl,
            lot_id=f"lot{i}", session_id=f"ses{i}", device_id=f"dev{i}",
            split=split, source="unit", license="test",
            unknown_variety=("TestVar" if lbl == "unknown" else ""),
        ))
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    res = audit_dataset(tmp_path, manifest, require_complete=False, max_border_gap=35.0)
    assert res["background_shortcut_warning"] is True
    assert res["cross_split_near_duplicates_sampled"] >= 1
    assert res["ready_for_field_evaluation"] is False

def test_mendeley_manual_import_checks(tmp_path):
    from import_mendeley_manual import import_manual, stage_7z, VERIFIED_ARCHIVES
    assert set(VERIFIED_ARCHIVES) == {"zafar-trays", "sethy-milled"}
    bad = tmp_path / "wrong.zip"
    bad.write_bytes(b"not the real archive")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        import_manual("zafar-trays", bad, tmp_path / "out", verify_only=True)
    with pytest.raises(ValueError, match="7-Zip"):
        stage_7z("sethy-milled", bad, tmp_path / "out7z", "0" * 64)

def test_deduplicate_sethy_unknowns(tmp_path):
    from deduplicate_sethy import deduplicate_sethy_unknowns
    koklu_cls = tmp_path / "koklu" / "files" / "Rice_Image_Dataset" / "Arborio"
    jhili_dir = tmp_path / "sethy" / "files" / "image_Dataset" / "Jhili"
    koklu_cls.mkdir(parents=True)
    jhili_dir.mkdir(parents=True)
    # 1 Koklu-overlap image, 2 identical valid images, 1 sub-96px image
    overlap_img = np.full((100, 100, 3), 10, dtype=np.uint8)
    valid_img = np.full((100, 100, 3), 90, dtype=np.uint8)
    tiny_img = np.full((48, 80, 3), 150, dtype=np.uint8)
    Image.fromarray(overlap_img).save(koklu_cls / "k1.png")
    Image.fromarray(overlap_img).save(jhili_dir / "overlap.png")
    Image.fromarray(valid_img).save(jhili_dir / "u1.png")
    Image.fromarray(valid_img).save(jhili_dir / "u2_dup.png")
    Image.fromarray(tiny_img).save(jhili_dir / "tiny.png")
    rep = deduplicate_sethy_unknowns(tmp_path / "sethy", tmp_path / "koklu", tmp_path / "out")
    assert rep["retained_total"] == 1
    assert rep["field_split_eligible"] is False
    assert rep["by_folder"]["Jhili"]["koklu_overlap"] == 1
    assert rep["by_folder"]["Jhili"]["internal_file_dup"] == 1
    assert rep["by_folder"]["Jhili"]["below_min_dim"] == 1





