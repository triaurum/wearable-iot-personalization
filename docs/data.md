# Datasets

Obtain CAPTURE-24 from the [Oxford repository](https://ora.ox.ac.uk/objects/uuid:99d7c092-d865-4a19-b096-cc16440cd001), ExtraSensory from the [UCSD dataset site](https://extrasensory.ucsd.edu/), and PAAWS Release 1 from the [official PAAWS download page](https://www.paawsstudy.org/data.html). Follow each provider's access, citation and usage terms. The PAAWS input is the **FreeLiving R1** archive, not SimFL+Lab or Release 2.

Use this directory structure:

```text
data/raw/
  capture24/
    annotation-label-dictionary.csv
    P001.csv.gz
    ...
  extrasensory/
    ExtraSensory.per_uuid_features_labels/
      <uuid>.features_labels.csv.gz  # uncompressed .csv is also accepted
    ExtraSensory.raw_measurements.raw_acc/raw_acc/<uuid>/
      <timestamp>.m_raw_acc.dat
    ExtraSensory.raw_measurements.watch_acc/watch_acc/<uuid>/
      <timestamp>.m_watch_acc.dat
  paaws/
    FreeLiving.zip
```

Keep CAPTURE-24 participant CSVs compressed. ExtraSensory's feature/label and raw accelerometer archives must be extracted to the paths above; the individual label CSVs can remain gzip compressed. Timestamped four-column accelerometer files retain their recorded times. XYZ-only watch files use the provider's nominal 25 Hz clock.

Rename the downloaded PAAWS FreeLiving ZIP to `FreeLiving.zip` and keep it compressed, or point to the original archive without copying it:

```shell
python run.py --paaws-zip /path/to/original_FreeLiving.zip preprocess --dataset paaws
```

The `PAAWSFL_ZIP` environment variable is also accepted. Archive internal paths must include `PAAWS_FreeLiving/DS_<id>/accel/DS_<id>-Free-LeftWrist.csv`, the corresponding other body locations, `label/DS_<id>-Free-label.csv`, and `notes/DS_<id>-Free-Recalls.csv`.

Run `python run.py preprocess --dataset all`. ExtraSensory within-block processing reads `data/processed/unified` directly and saves its own split under `data/processed/extrasensory_within_block/split`.

Generated arrays are stored under `data/processed/`, client training arrays under `data/clients/`, and feature/prediction caches under `data/derived/`. PAAWS continuous 30-Hz intermediates use `data/intermediates/paaws_30hz/`.

CAPTURE-24 and PAAWS use 10-second windows at 30 Hz; ExtraSensory uses a 10-second segment at each annotated minute at 25 Hz. Processed arrays contain `X`, `y` and window-start `t`. Split arrays use `part=-1/0/1/2/3` for unused/adaptation/selection/visible/scoring. The 35/25/40 split and dataset-specific caps are recorded in `configs/datasets.json` and implemented in the preprocessing modules.

Reference cohort sizes are 151 training/150 evaluation clients for CAPTURE-24 (149 in temporal replay), 19 PAAWS participants after alignment exclusion, and 60 ExtraSensory participants (59 eligible in the within-block analysis). Five-fold held-out training is used for CAPTURE-24 and PAAWS; ExtraSensory is a supporting participating-client analysis.
