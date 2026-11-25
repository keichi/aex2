"""Write a THREDDS catalog that serves the OISST daily files as one OPeNDAP dataset.

The files are joined along time by an NcML aggregation embedded in the catalog. Each
file's time is given as coordValue, so THREDDS need not open 16,071 files to learn
them. Paths are as the container sees them (/data/oisst/<year>/...).

Usage: python usecases/opendap/mkcatalog.py <oisst_dir> <catalog.xml>
"""

import sys
from datetime import date
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
files = sorted(src.glob("[0-9][0-9][0-9][0-9]/oisst-avhrr-v02r01.*.nc"))
# The files count time in days since 1978-01-01 12:00.
epoch = date(1978, 1, 1)
lines = []
for p in files:
    d = p.name.split(".")[1][:8]
    days = (date(int(d[:4]), int(d[4:6]), int(d[6:8])) - epoch).days
    loc = f"/data/oisst/{p.parent.name}/{p.name}"
    lines.append(f'        <netcdf location="{loc}" coordValue="{days}"/>')

out.write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<catalog name="AEX2 use cases" xmlns="http://www.unidata.ucar.edu/namespaces/thredds/InvCatalog/v1.0"
         xmlns:xlink="http://www.w3.org/1999/xlink">
  <service name="odap" serviceType="OPENDAP" base="/thredds/dodsC/"/>
  <dataset name="OISST v2.1 daily" ID="oisst" urlPath="oisst/sst.day" serviceName="odap">
    <netcdf xmlns="http://www.unidata.ucar.edu/namespaces/netcdf/ncml-2.2">
      <aggregation dimName="time" type="joinExisting">
{chr(10).join(lines)}
      </aggregation>
    </netcdf>
  </dataset>
</catalog>
""")
print(len(files), "files")
