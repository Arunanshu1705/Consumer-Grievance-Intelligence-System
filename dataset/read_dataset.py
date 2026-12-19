# pip install pyarrow fsspec aiohttp requests pandas
import fsspec, pyarrow as pa, pyarrow.parquet as pq, requests

MANIFEST = "https://app.ideascore.online/api/public/downloads/m/eyJvIjoicGFuaWl0IiwiZiI6ImRzOmRsXzIyOGY0NGM1NzY5MyIsInAiOiJmZWVkIiwiZSI6MTc5ODIyMTY3NSwicyI6ImRzbTphcHBsX2JhYmNiYWExZDQwMTpvZGlzaGEtZW5lcmd5LWlubm92YXRpb24taGFja2F0aG9uLTIwMjc6ZGxfMjI4ZjQ0YzU3NjkzOjAifQ.LJD428W2XRFuy8no3NiZS6_3tuEjnhcno8ZyCFsk6p0"
files = requests.get(MANIFEST, timeout=60).json()["files"]   # path, size and url of every file
http = fsspec.filesystem("https")

def read(part="", columns=None):
    """Reads only the columns (and row groups) it needs, straight from storage."""
    tables = []
    for f in files:
        if f["path"].endswith(".parquet") and part in f["path"]:
            with http.open(f["url"], "rb", block_size=8 * 2**20) as fh:
                tables.append(pq.read_table(fh, columns=columns))
    return pa.concat_tables(tables).to_pandas()

train = read("/train/")
print(train.shape)
print("\nDataset Information:")
print(train.info())

print("\nFirst 5 Rows:")
print(train.head())

print("\nColumn Names:")
print(train.columns.tolist())

print("\nMissing Values:")
print(train.isnull().sum())
print("\nComplaint Type Distribution:")
print(train["complaint_type"].value_counts())

print("\nComplaint Sub-Type Distribution:")
print(train["complaint_sub_type"].value_counts())

print("\nOffice Distribution:")
print(train["office_that_resolved_it"].value_counts())

print("\nComplaint Status Distribution:")
print(train["complaint_status"].value_counts())

print("\nSource Distribution:")
print(train["source"].value_counts())