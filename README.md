# Autonomous Optoelectronic Tweezers with Multi-Feature Visual Fusion for Ultra-Stable Optofluidic Micromanipulation

Supporting software for the accompanying *Lab on a Chip* article.

**Repository:** https://github.com/VikingWei/autonomous-optoelectronic-tweezers

## Authors

Jing Wei, Gong Li, Zongliang Guo, Zhihao Chen, Zonghao Li, Yuanxing Geng, Kangfu Chen, Huiliang Cao, Xiaoyi Wang, Hainan Xie, Wei Xie, Yanfeng Zhang, Yujie Chen, Hang Li, Meiyi Zhou,\* Rongxin Fu,\* Huikai Xie, Steven L. Neale, and Shuailong Zhang\*

## Corresponding authors

- **Meiyi Zhou** — State Key Laboratory of Chips and Systems for Advanced Light Field Display, School of Integrated Circuits and Electronics, Beijing Institute of Technology, Beijing 100081, China; Email: meiyi.zhou@bit.edu.cn
- **Rongxin Fu** — School of Medical Technology, Beijing Institute of Technology, Beijing 100081, China; Email: furongxin@bit.edu.cn
- **Shuailong Zhang** — State Key Laboratory of Chips and Systems for Advanced Light Field Display, School of Integrated Circuits and Electronics, Beijing Institute of Technology, Beijing 100081, China; Email: shuailong.zhang@bit.edu.cn

## Overview

This repository provides the real-time visual detection, multi-object tracking, escape assessment, and closed-loop control software used in the autonomous optoelectronic tweezers (OET) system.

The software pipeline:

1. Acquires live frames from the experimental imaging stream (Windows named pipe).
2. Detects light spots (`LightSpot`) and target beads (`TargetBead`) using a YOLO model.
3. Tracks targets with DeepSort.
4. Evaluates escape-related features in ROI patches (distance, speed, escape probability).
5. Performs closed-loop adjustment of spot radius / velocity and signal-generator settings via local device APIs.
6. Displays status and tracking information in a DearPyGui interface ("LightSpot Tracker").

## System requirements

- **OS:** Windows (named-pipe frame acquisition and `pywin32` are required for the full experimental workflow)
- **Python:** 3.9+ recommended
- **Hardware (full closed-loop experiment):**
  - Optoelectronic tweezers / imaging setup providing the named-pipe video stream
  - Local signal-generator service (default: `http://localhost:11688`)
  - Optional CUDA GPU for accelerated inference

> Readers without the laboratory hardware can inspect the source code, configuration, and method parameters, but cannot reproduce the full closed-loop experiment. Access to laboratory-specific hardware interfaces and trained model weights required for full experimental reproduction may be obtained from the corresponding authors upon reasonable request.

## Installation

```bash
git clone https://github.com/VikingWei/autonomous-optoelectronic-tweezers.git
cd autonomous-optoelectronic-tweezers
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Place the trained ONNX model in the working directory (default filename used in code: `yolo11s-0620-800size.onnx`), or update `MODEL_PATH` accordingly.

## Running

```bash
python escape_detector.py
```

GUI controls:

- **Start** — begin processing
- **Stop** — pause processing
- **Exit** — shut down the application

## Key parameters

| Parameter | Role |
|-----------|------|
| `PIPE_NAME` | Named pipe for live frame acquisition |
| `MODEL_PATH` | YOLO ONNX model path |
| `MAIN_TARGET_CLASS` / `ROI_TARGET_CLASS` | `LightSpot` / `TargetBead` |
| `ESCAPE_PROB_THRESHOLD` | Escape decision threshold |
| `RADIUS_STEP` / `RADIUS_MAX` | Spot radius adjustment |
| `VOLTAGE_STEP` / `VOLTAGE_MAX` | Signal-generator voltage limits |
| `SIGNAL_GENERATOR_HOST` | Local device API base URL |

## Versioning

The version of the code associated with this study is **v1.0.0**.

Please refer to the release tag cited in the article when reproducing results. A DOI-minted archive (e.g. Zenodo) will be added upon publication.

## Citation

If you use this software, please cite:

> Jing Wei, Gong Li, Zongliang Guo, Zhihao Chen, Zonghao Li, Yuanxing Geng, Kangfu Chen, Huiliang Cao, Xiaoyi Wang, Hainan Xie, Wei Xie, Yanfeng Zhang, Yujie Chen, Hang Li, Meiyi Zhou, Rongxin Fu, Huikai Xie, Steven L. Neale and Shuailong Zhang. Autonomous Optoelectronic Tweezers with Multi-Feature Visual Fusion for Ultra-Stable Optofluidic Micromanipulation. *Lab on a Chip*, under review. Software: https://github.com/VikingWei/autonomous-optoelectronic-tweezers

Also see `CITATION.cff`.

## License

This software is released under the [MIT License](LICENSE).

## Contact

For questions related to the software or experimental system, please contact the corresponding authors listed above.
