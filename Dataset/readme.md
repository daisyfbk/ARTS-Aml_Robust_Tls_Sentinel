# Dataset

This folder contains all the data processing scripts, analysis tools, and processed datasets for the TLS 1.3 encrypted traffic flows used throughout the project.

> **Note:** Raw captures (PCAP/CSV) must be placed under `Dataset/RawData/` before running any script. The processed `.pkl` files in `Data/` are committed to the repository **except for the RealDataset portion**, which cannot be redistributed (see [Licensing and Citation Requirements](#licensing-and-citation-requirements) below).

---

## Directory Structure

```
Dataset/
├── readme.md
│
├── ScriptDatasets/                   # Scripts to convert raw captures into .pkl format
│   ├── doh_script.py
│   ├── ms_script.py
│   ├── real_script.py                # Script only — output not redistributed, see licensing section
│   ├── tranco_script.py
│   └── cipherspectrum_script.py
│
├── Analysis/
│   └── analyzer.py
│
├── RawData/                          # Raw captures (NOT committed — place files here)
│   ├── DoH/benign/                   # DoHBrw-2020 benign .pcap files
│   ├── DoH/malicious/                # DoHBrw-2020 malicious .pcap files
│   ├── ms/ms-full.csv                # MetaSploit C2 CSV
│   ├── realDataset/                  # Real-world .pcap files
│   ├── tranco/                       # Tranco .pcap files
│   └── cipherspectrum/               # CipherSpectrum .pcap files (per cipher subfolders)
│
└── Data/                             # Processed .pkl files (committed, except realDataset/)
    ├── DoH/                          # benign_flows.pkl, malicious_flows.pkl
    ├── ms/                           # ms_flows.pkl
    ├── realDataset/                  # NOT committed — generate locally via real_script.py, see note below
    ├── tranco/                       # TLS13_tranco_flows.pkl (+ TLS12 if raw captures provided)
    └── cipherspectrum/               # aes-128-gcm_flows.pkl, aes-256-gcm_flows.pkl, chacha20-poly1305_flows.pkl
                                       # LICENSE.txt (CC BY-NC 4.0 notice, included in this folder)
```

---

## Data Flow Overview

Each script in `ScriptDatasets/` reads raw data (PCAP or CSV) from `RawData/`, extracts TLS 1.3 flows, and saves the results as a `.pkl` file inside `Data/`.

All extracted flows share a uniform per-packet dictionary format:

```python
{
    'length': int,      # Packet size in bytes
    'direction': int,   # 1 = client→server, -1 = server→client
    'iat': float        # Inter-arrival time in seconds (0.0 for the first packet)
}
```

Each flow is a list of up to 20 such packet dictionaries.

---

## Licensing and Citation Requirements

Each dataset used in this project carries its own license and citation terms. Redistribution of the processed `.pkl` files in this repository complies with the following requirements. **Any downstream use of this repository's `Data/` folder must preserve these citations.**

| Dataset | Redistribution | Required citation / condition |
|---|---|---|
| Tranco | Processed `.pkl` committed | Cite Barradas et al. (see below) |
| MetaSploit | Processed `.pkl` committed | Cite Barradas et al. (see below) |
| DoHBrw-2020 (DoH) | Processed `.pkl` committed | Cite DoHMeter **and** MontazeriShatoori et al. (see below) |
| CipherSpectrum | Processed `.pkl` committed | Cite the original dataset paper (see below); derived portion remains subject to **CC BY-NC 4.0** — see `Data/cipherspectrum/LICENSE.txt` |
| RealDataset | **Not redistributed** | Only the conversion script (`real_script.py`) is included; raw/processed data must be obtained directly from the original source |

### Tranco and MetaSploit

Both the Tranco-derived and MetaSploit-derived flows in this repository originate from the in-house datasets released alongside:

> D. Barradas, C. Novo, B. Portela, S. Romeiro, and N. Santos, "Extending C2 Traffic Detection Methodologies From TLS 1.2 to TLS 1.3-enabled Malware," in *Proceedings of the 27th International Symposium on Research in Attacks, Intrusions and Defenses (RAID 2024)*, Padua, Italy, September 30–October 2, 2024.

These in-house datasets are hosted by the original authors and can be obtained directly from:

- MetaSploit (MS) dataset: [osf.io/b64e5](https://osf.io/b64e5/)
- Tranco Web TLS 1.2 & TLS 1.3 dataset: [osf.io/zq9vs](https://osf.io/zq9vs/)

The authors explicitly permit reuse of these datasets ("feel free to use these datasets for other experiments"), on the condition that any such use includes a citation of their work. Any use or redistribution of the `tranco/` and `ms/` processed data in this repository must therefore include the citation above.

> **Note on MTA and DoHBrw (as re-shared by Barradas et al.):** the same authors also redistribute preprocessed CSV files derived from the public MTA and DoHBrw-2020 datasets, purely for reproducibility convenience. They explicitly state they are *not* the original authors of MTA or DoHBrw, and recommend using the original sources and citing the original authors directly for any research use. This project follows that guidance: our `DoH/` processed data is attributed directly to the DoHBrw-2020 authors (see below), not to Barradas et al.

### DoHBrw-2020 (DoH)

Source: [DoHBrw-2020 dataset](https://www.unb.ca/cic/datasets/dohbrw-2020.html) (University of New Brunswick / CIC).

License: redistribution, republishing, and mirroring of the CIRA-CIC-DoHBrw-2020 dataset is permitted in any form, provided that any use or redistribution includes a citation to **DoHMeter** and to the following paper:

> Mohammadreza MontazeriShatoori, Logan Davidson, Gurdip Kaur, and Arash Habibi Lashkari, "[Detection of DoH Tunnels using Time-series Classification of Encrypted Traffic](https://www.semanticscholar.org/paper/Detection-of-DoH-Tunnels-using-Time-series-of-MontazeriShatoori-Davidson/8c5e5df92c119bff25095b79ea37b1f62ab0a511)," The 5th IEEE Cyber Science and Technology Congress, Calgary, Canada, August 2020.

Both citations must be included whenever the `DoH/` processed data is used or redistributed.

### CipherSpectrum

Source: [CipherSpectrum](https://cgi.cse.unsw.edu.au/~cspectrum/) — TLS 1.3 encrypted network traffic dataset.

Original dataset citation (required for any use):

> N. Wickramasinghe, A. Shaghaghi, G. Tsudik, and S. Jha, "SoK: Decoding the Enigma of Encrypted Network Traffic Classifiers," in *2025 IEEE Symposium on Security and Privacy (S&P)*, pp. 1825–1843, May 2025, doi: 10.1109/SP61157.2025.00165.

The CipherSpectrum dataset is licensed under **CC BY-NC 4.0** (free use granted in perpetuity for academic and non-commercial research; commercial use requires prior permission from the authors). The `cipherspectrum/` processed data included in this repository is a **derived portion** of the original dataset and therefore **remains subject to the CC BY-NC 4.0 terms**: attribution to the original authors is required, and use is restricted to non-commercial purposes.

A dedicated **`LICENSE.txt`** file is included directly inside `Dataset/Data/cipherspectrum/`, containing the full citation, BibTeX entry, and CC BY-NC 4.0 terms. This ensures the license travels with the data even if this folder is copied or redistributed independently of the rest of the repository. Any redistribution of this derived data must retain that `LICENSE.txt` file (or an equivalent notice) alongside the `.pkl` files.

### Real Dataset (not redistributed)

Source: [Real dataset](https://springernature.figshare.com/articles/dataset/Tracffic_data_from_real_network_environment/28380347) — W. Jiang, B. Zhang, Q.-X. Zhu, and C.-H. Liao, "A Real Network Environment Dataset for Traffic Analysis," *Scientific Data*, 2025.

This dataset is released under **CC BY-NC-ND 4.0**, which explicitly prohibits sharing derived/adapted material. For this reason, **no raw or processed data derived from this dataset is included or redistributed in this repository**. Only the conversion script `real_script.py` is provided, so that users can independently download the original data from the source above and regenerate `realDataset_tls13_flows.pkl` locally. The resulting `.pkl` file must not be redistributed and should be treated as strictly local/private output — it must not be committed to `Data/realDataset/`.

---

## How to Place Raw Data and Run Each Script

### DoHBrw-2020 (`doh_script.py`)

Source: [DoHBrw-2020 dataset](https://www.unb.ca/cic/datasets/dohbrw-2020.html) - PCAP files of benign and malicious DNS-over-HTTPS traffic.

**Place raw PCAPs at:**
```
Dataset/RawData/DoH/benign/       <- Benign DoH .pcap files
Dataset/RawData/DoH/malicious/    <- Malicious DoH .pcap files
```

**Run:**
```bash
python ScriptDatasets/doh_script.py
```

**Output:** `Dataset/Data/DoH/benign_flows.pkl`, `Dataset/Data/DoH/malicious_flows.pkl`

The script processes every `.pcap` file found in the input folders, identifies TLS 1.3 flows (by detecting ServerHello with `supported_version=0x0304`), and groups up to 20 packets per bidirectional flow.

---

### MetaSploit (`ms_script.py`)

Source: [MetaSploit C2 dataset](https://osf.io/b64e5/overview) - CSV of synthetic C2 traffic flows (all malicious).

**Place raw CSV at:**
```
Dataset/RawData/ms/ms-full.csv
```

**Run:**
```bash
python ScriptDatasets/ms_script.py
```

**Output:** `Dataset/Data/ms/ms_flows.pkl`

The script reads the CSV (columns: `tls_b_0..19`, `tls_dir_0..19`, `tls_ipt_0..19`, `start_time`), converts each row to a flow, maps directions to the `{-1, 1}` convention, and converts IAT from milliseconds to seconds. Flows with fewer than 3 packets are discarded.

> **Note:** Because this dataset originates from CSV rather than PCAP, each packet dictionary also includes a `'timestamp': float` field (absolute timestamp derived from `start_time` + cumulative IAT). This field is not present in the PCAP-based datasets.

---

### Real Dataset (`real_script.py`)

Source: [Real dataset](https://springernature.figshare.com/articles/dataset/Tracffic_data_from_real_network_environment/28380347) - Authentic, non-synthetic internet traffic captured via production access network sensors (BRAS/ONU), mitigating laboratory bias.

**Place raw PCAPs at:**
```
Dataset/RawData/realDataset/       <- .pcap files (any subfolder structure)
```

**Run:**
```bash
python ScriptDatasets/real_script.py
```

**Output:** `Dataset/Data/realDataset/realDataset_tls13_flows.pkl` (local only — not committed, not redistributable)

The script recursively walks the input folder, extracts TLS 1.3 flows, and labels them all as benign.

> **License notice:** this dataset is CC BY-NC-ND 4.0. Only this conversion script is distributed with the repository; you must download the raw data yourself from the source above and generate the `.pkl` file locally. Do not commit or redistribute the resulting file — see [Licensing and Citation Requirements](#licensing-and-citation-requirements).

---

### Tranco (`tranco_script.py`)

Source: [Tranco top-sites list](https://osf.io/zq9vs/) - Standard web browsing sessions generated from top-tier domains.

**Place raw PCAPs at:**
```
Dataset/RawData/tranco/
```

**Run:**
```bash
python ScriptDatasets/tranco_script.py
```

**Output:** `Dataset/Data/tranco/TLS13_tranco_flows.pkl`

---

### CipherSpectrum (`cipherspectrum_script.py`)

Source: [Cypherspectrum](https://cgi.cse.unsw.edu.au/~cspectrum/) - Cryptographic analysis traffic across modern suites.

**Place raw PCAPs at:**
```
Dataset/RawData/cipherspectrum/aes-128-gcm/         <- .pcap files
Dataset/RawData/cipherspectrum/aes-256-gcm/         <- .pcap files
Dataset/RawData/cipherspectrum/chacha20-poly1305/   <- .pcap files
```

**Run:**
```bash
python ScriptDatasets/cipherspectrum_script.py
```

**Output:**
- `Dataset/Data/cipherspectrum/aes-128-gcm_flows.pkl`
- `Dataset/Data/cipherspectrum/aes-256-gcm_flows.pkl`
- `Dataset/Data/cipherspectrum/chacha20-poly1305_flows.pkl`

---

## Data Subdirectories

After running all scripts, `Data/` should contain the following subdirectories with `.pkl` files:

| Folder | Contents | Type | Redistributed in repo |
|---|---|---|---|
| `DoH/` | `benign_flows.pkl`, `malicious_flows.pkl` | Benign + Malicious | Yes |
| `ms/` | `ms_flows.pkl` | Malicious (all) | Yes |
| `realDataset/` | `realDataset_tls13_flows.pkl` | Benign | **No — local only** |
| `tranco/` | `TLS13_tranco_flows.pkl` | Benign | Yes |
| `cipherspectrum/` | `aes-128-gcm_flows.pkl`, `aes-256-gcm_flows.pkl`, `chacha20-poly1305_flows.pkl`, `LICENSE.txt` | Benign | Yes (CC BY-NC 4.0 applies, see `LICENSE.txt`) |

---

## Analysis Tool

`Analysis/analyzer.py` scans all `.pkl` files in a directory, counts flows by class (benign / malicious / unknown), and produces a formatted table report and a pie chart.

**Run:**
```bash
python Analysis/analyzer.py
```

By default, it analyzes the `Data/` folder, picking up each `.pkl` from its own subfolder (`DoH/`, `ms/`, `realDataset/`, `tranco/`, `cipherspectrum/`). To analyze a different directory, modify the `used_data_dir` variable in the script.