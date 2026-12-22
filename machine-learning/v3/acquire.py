"""Safely stage publisher ZIP downloads and inventory their actual contents.
No automatic cultivar inference, provenance invention, or training split assignment.
"""
import argparse
import csv
import hashlib
import json
import shutil
import stat
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath, PureWindowsPath

SOURCES = {
    "zafar-trays": {"doi":"10.17632/jcgmmpbv6g.1","url":"https://data.mendeley.com/datasets/jcgmmpbv6g/1","license":"CC BY 4.0","role":"auxiliary_segmentation"},
    "sethy-milled": {"doi":"10.17632/c5y6gjwdzh.1","url":"https://data.mendeley.com/datasets/c5y6gjwdzh/1","license":"CC BY 4.0","role":"auxiliary_classification"},
    "koklu-2021": {"doi":"10.1016/j.compag.2021.106285","url":"https://www.muratkoklu.com/datasets/","license":"Verify original terms (HF mirror tagged cc0-1.0)","role":"auxiliary_controlled_benchmark"},
}
IMAGE_SUFFIXES={".jpg",".jpeg",".png",".bmp",".tif",".tiff",".webp"}

def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def safe_members(archive,max_bytes,max_files):
    seen=set()
    total=0
    entries=archive.infolist()
    if len(entries)>max_files:
        raise ValueError("Archive exceeds file-count limit.")
    for info in entries:
        name=info.filename.replace(chr(92),"/")
        path=PurePosixPath(name)
        if (not name or path.is_absolute() or PureWindowsPath(name).drive or
                ".." in path.parts or any(":" in p or p.rstrip(" .")!=p for p in path.parts) or
                stat.S_ISLNK(info.external_attr>>16)):
            raise ValueError(f"Unsafe archive member: {name}")
        if not path.parts:
            raise ValueError("Empty member path.")
        key="/".join(path.parts).casefold()
        if key in seen:
            raise ValueError(f"Duplicate archive path: {name}")
        seen.add(key)
        total+=info.file_size
        if total>max_bytes:
            raise ValueError("Archive exceeds expanded-size limit.")
        if info.flag_bits&1:
            raise ValueError("Encrypted archives are not supported.")
        yield info,path

def inspect_tree(directory, output):
    """Inventory filenames without inferring class labels."""
    folders=Counter()
    extensions=Counter()
    image_count=0
    annotation_count=0
    with output.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.writer(stream)
        writer.writerow(["relative_path","bytes","extension","kind"])
        for p in sorted(directory.rglob("*")):
            if not p.is_file():
                continue
            rel=p.relative_to(directory)
            ext=p.suffix.lower()
            kind="image" if ext in IMAGE_SUFFIXES else "annotation_candidate" if ext in {".txt",".xml",".json",".yaml",".yml",".csv"} else "nested_archive" if ext in {".zip",".rar",".7z",".gz",".tar"} else "other"
            image_count+=kind=="image"
            annotation_count+=kind=="annotation_candidate"
            if kind=="image":
                folders[str(rel.parent)]+=1
            extensions[ext]+=1
            writer.writerow([rel.as_posix(),p.stat().st_size,ext,kind])
    return {"images_by_folder":dict(folders),"extensions":dict(extensions),
            "image_file_count":image_count,"annotation_candidate_count":annotation_count}

def stage(source,archive,output,max_gib=30,max_files=250000,expected_sha256=None):
    archive,output=Path(archive).resolve(),Path(output).resolve()
    if source not in SOURCES:
        raise ValueError("Unknown publisher source.")
    if not archive.is_file():
        raise ValueError("Archive file does not exist.")
    with archive.open("rb") as fh:
        magic = fh.read(6)
    if magic == b"7z\xbc\xaf\x27\x1c":
        raise ValueError(
            "Archive is 7-Zip (.7z), not ZIP (e.g. Sethy Milled Rice Dataset.7z). "
            "Verify SHA-256 first, extract safely with `7z x` into an isolated directory, "
            "or repack as ZIP before running acquire.py."
        )
    if not zipfile.is_zipfile(archive):
        raise ValueError("Supply an actual publisher ZIP; HTML downloads are not datasets.")
    if output.exists():
        raise FileExistsError("Output exists; never overwrite imported source data.")
    if not 0<max_gib<=100 or not 0<max_files<=1000000:
        raise ValueError("Invalid extraction limits.")
    digest=sha256(archive)
    if expected_sha256 and expected_sha256.lower()!=digest:
        raise ValueError("Archive SHA-256 mismatch.")
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix=".acquire-",dir=output.parent))
    try:
        data=tmp/"files"
        data.mkdir()
        with zipfile.ZipFile(archive) as z:
            members=list(safe_members(z,int(max_gib*1024**3),max_files))
            required=sum(info.file_size for info,_ in members)
            if shutil.disk_usage(tmp).free<required+64*1024**2:
                raise OSError("Insufficient free disk space.")
            for info,rel in members:
                target=data.joinpath(*rel.parts)
                if info.is_dir():
                    target.mkdir(parents=True,exist_ok=True)
                else:
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with z.open(info) as src,target.open("xb") as dst:
                        shutil.copyfileobj(src,dst,1024*1024)
        report=inspect_tree(data,tmp/"inventory.csv")
        report.update({"source":source,**SOURCES[source],"archive_name":archive.name,
                       "archive_bytes":archive.stat().st_size,"archive_sha256":digest,
                       "publisher_hash_supplied":bool(expected_sha256),
                       "status":"extracted_not_label_reviewed","field_split_eligible":False})
        (tmp/"source_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        if output.exists():
            raise FileExistsError("Output appeared during extraction.")
        tmp.rename(output)
        return report
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",choices=SOURCES,required=True)
    p.add_argument("--archive",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--max-gib",type=float,default=30)
    p.add_argument("--expected-sha256")
    a=p.parse_args()
    report=stage(a.source,a.archive,a.out,a.max_gib,expected_sha256=a.expected_sha256)
    print(json.dumps({k:v for k,v in report.items() if k!="images_by_folder"},indent=2))

if __name__=="__main__":
    main()
