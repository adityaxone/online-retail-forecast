"""Download UCI Online Retail II (~45 MB) and convert both Excel sheets to one csv.gz.

    python download_data.py
"""
import io
import zipfile
from urllib.request import urlopen

import pandas as pd

from retail.clean import RAW

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"

if __name__ == "__main__":
    RAW.parent.mkdir(exist_ok=True)
    print("downloading", URL)
    with zipfile.ZipFile(io.BytesIO(urlopen(URL).read())) as z:
        with z.open("online_retail_II.xlsx") as f:
            sheets = pd.read_excel(f, sheet_name=None)  # two sheets: 2009-10 and 2010-11
    pd.concat(sheets.values(), ignore_index=True).to_csv(RAW, index=False)
    print("wrote", RAW)
