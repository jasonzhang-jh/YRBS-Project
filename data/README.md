# CDC YRBS data

Use the **2023 national** YRBS files. From the repository root, run:

```sh
mkdir -p data/raw
curl -fL 'https://www.cdc.gov/yrbs/files/2023/XXH2023_YRBS_Data.dat' -o data/raw/XXH2023_YRBS_Data.dat
curl -fL 'https://www.cdc.gov/yrbs/files/2023/2023XXH-SAS-Input-Program.sas' -o data/raw/input.sas
curl -fL 'https://www.cdc.gov/yrbs/media/pdf/2023/2023_National_YRBS_Data_Users_Guide508.pdf' -o data/raw/guide.pdf
```

The audit compares the data against expected sample and outcome counts and records file hashes. For the original hashes, see the [saved data audit](../results/data/data_audit.json). If you already have the files, put them in `data/raw/` with the names above or set `YRBS_DATA_DIR` to their directory.

[CDC YRBS data and documentation](https://www.cdc.gov/yrbs/data/index.html)
