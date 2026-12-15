# Author: Codex (IIC)
"""Index regular episode files and archive each design stage without overwriting original data."""
import argparse
import csv
import gzip
import hashlib
import io
from pathlib import Path
import tarfile


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("archive_dir",type=Path)
    parser.add_argument("report_dir",type=Path)
    args = parser.parse_args()
    args.archive_dir.mkdir(parents=True,exist_ok=False)
    with (args.report_dir/"raw-files.csv.gz").open("xb") as compressed, gzip.GzipFile(
        filename="",fileobj=compressed,mode="wb",mtime=0) as gz, io.TextIOWrapper(gz,encoding="utf8",newline="") as index, (
        args.report_dir/"raw-archives.csv").open("x",newline="") as archive_file:
        rows = csv.writer(index)
        rows.writerow(("path_under_matrix_root","bytes","sha256"))
        archives = csv.writer(archive_file)
        archives.writerow(("stage","archive","files","bytes","sha256"))
        for stage in sorted(args.root.glob("M[0-5]")):
            path=args.archive_dir/(stage.name+".tar.gz")
            files=sorted(p for p in stage.rglob("*") if p.is_file())
            with path.open("xb") as raw, gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0,compresslevel=1) as out, tarfile.open(fileobj=out,mode="w|") as tar:
                for f in files:
                    rel=str(f.relative_to(args.root))
                    rows.writerow((rel,f.stat().st_size,digest(f)))
                    info=tar.gettarinfo(str(f),rel)
                    info.mtime=info.uid=info.gid=0
                    info.uname=info.gname=""
                    with f.open("rb") as data:
                        tar.addfile(info,data)
            archives.writerow((stage.name,path.name,len(files),path.stat().st_size,digest(path)))


if __name__=="__main__":
    main()
