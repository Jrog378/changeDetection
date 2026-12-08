"""Download OPERA L2 CSLC-S1 bursts over Fort Myers Beach (Aug-Oct 2022) from ASF; token from ~/.earthdata_token."""
import pathlib
from concurrent.futures import ThreadPoolExecutor
import asf_search as asf

OUT = pathlib.Path("/Users/justin/School/data/SAR/opera_cslc")
WKT = "POLYGON((-81.965 26.385,-81.84 26.385,-81.84 26.5,-81.965 26.5,-81.965 26.385))"


def main():
    s = asf.ASFSession()
    s.auth_with_token(pathlib.Path.home().joinpath(".earthdata_token").read_text().strip())
    r = asf.search(dataset="OPERA-S1", processingLevel="CSLC", intersectsWith=WKT, start="2022-08-01", end="2022-10-25")
    todo = [g for g in r if not (OUT / g.properties["fileName"]).exists()]
    print(len(todo), "to download", flush=True)

    def get(g):
        g.download(path=str(OUT), session=s)
        print("got", g.properties["fileName"], flush=True)

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(get, todo))
    print("DONE", len(list(OUT.glob("*.h5"))), "files", flush=True)


if __name__ == "__main__":
    main()
