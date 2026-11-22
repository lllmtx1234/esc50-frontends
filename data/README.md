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
