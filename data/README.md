# Data directory

The dataset itself is **not** in this repository (ESC-50's licence does not
allow redistribution). This folder only documents how to obtain and lay it out.

## 1. Get ESC-50

```bash
git clone https://github.com/karolpiczak/ESC-50.git
# or download the archive from https://github.com/karolpiczak/ESC-50/archive/master.zip
```

Source: Piczak, K. J. (2015). *ESC: Dataset for Environmental Sound
Classification*. Interspeech 2015. 50 classes x 40 clips, 5 s each, 22050 Hz.

## 2. Expected layout

```
data/                                  <- CPS_BASE points here
├── ESC-50-master/
│   ├── meta/esc50.csv                 # filename, fold, target, category
│   └── audio/*.wav                    # 2000 clips
└── features/                          # created by the scripts in src/01_data
    ├── mel/<stem>.npy                 # 1x128x216 float32, ~110 KB each
    ├── mfcc/<stem>.npy                # 1x40x216  float32, ~35 KB each
    └── yamnet/<stem>.npy              # 1024-d float32
```

Total feature cache is roughly 300-400 MB; the raw audio is about 600 MB.

## 3. Build the cache

```bash
python src/01_data/split_folds.py        # check the fold table
python src/01_data/build_mel_mfcc.py     # log-mel + MFCC
python src/01_data/build_yamnet.py       # frozen YAMNet embeddings
```

## 4. Point the code at this folder

```bash
export CPS_BASE=/absolute/path/to/data        # Linux / macOS
setx CPS_BASE "D:\absolute\path\to\data"   # Windows, then open a new shell
```

Without `CPS_BASE`, the scripts use `<repo>/data`.

## 5. Get UrbanSound8K (Stage 3 cross-dataset check)

US8K contains 8,732 excerpts, 10 folds, 10 classes; clips are ≤4 s and their
original sample rate / channel / bit depth vary, so the loader resamples to
22050 Hz mono. Obtain it from one of:

- Official page (browser form or the `soundata` package):
  https://urbansounddataset.weebly.com/urbansound8k.html
- Kaggle mirror (requires a Kaggle account): `chrisfilo/urbansound8k`

Expected layout under the same `CPS_BASE` folder:

```
data/
├── UrbanSound8K/
│   ├── metadata/UrbanSound8K.csv   # slice_file_name, fold, classID, class, ...
│   └── audio/fold1 ... fold10/*.wav
└── features_us8k/                  # created by the Stage 3 feature script
    ├── mel/<stem>.npy              # 128 x 216 float32
    └── mfcc/<stem>.npy             # 40  x 216 float32
```

Build the US8K cache after the audio is in place:

```bash
python src/01_data/build_us8k_features.py
```

The time axis is padded / truncated to 216 frames to match the ESC-50 cache;
the frequency bands and front-end parameters are identical to the ESC-50 run.
