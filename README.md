<h1 align="center">Do Spinning Radar Doppler Velocity Measurements<br>Improve Vehicle Detection and Tracking?</h1>

<p align="center">
  Eric Xie &nbsp;·&nbsp; Daniil Lisus &nbsp;·&nbsp; Timothy D. Barfoot<br>
  Robotics Institute, University of Toronto
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.21000"><img src="https://img.shields.io/badge/arXiv-2609.21000-b31b1b.svg" alt="arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license"></a>
</p>

Spinning FMCW radars see 360° around the vehicle and keep working in bad weather, and
recent work has shown that they can also measure a Doppler velocity for every azimuth.
This repository holds the code for our paper, which asks whether those Doppler
measurements make radar vehicle detection and tracking better. It contains:

1. an **automatic labelling pipeline** that labels the Boreas Road Trip (Boreas-RT)
   dataset from lidar and transfers the labels to radar,
2. **Doppler undistortion** of the radar image for detection, and
3. a **Doppler velocity prior** for tracking.

---

## Overview

### 1. Automatic labelling: lidar to radar

No dataset with Doppler-enabled spinning radar has ground-truth vehicle labels. We
label all 643 km of Boreas-RT with an ensemble of fine-tuned lidar detectors, track
the detections offline, fit a continuous-time trajectory to every vehicle and sample
it at the instant the radar beam swept that vehicle. Over 250 km of vehicle-dense
routes are then used to train the radar detectors.

<p align="center">
  <img src="docs/media/labelling.webp" width="860" alt="Lidar labels and the same labels transferred to the radar scan">
</p>

Code: [`LIDAR_Groundtruth/`](LIDAR_Groundtruth)

### 2. Doppler undistortion for detection

A moving radar measures every range with a Doppler shift, which displaces returns
along the beam. We estimate the ego velocity from the radar's own Doppler
measurements and undo this distortion before the image is passed to the detector.

<p align="center">
  <img src="docs/media/undistortion.webp" width="860" alt="A radar scan before and after Doppler undistortion">
</p>

Code: [`RADAR_Detection/`](RADAR_Detection), with reimplementations of the RaFD and
SIRA detectors in [`RADAR_Detection/third_party/`](RADAR_Detection/third_party)

### 3. Doppler velocity prior for tracking

At 4 Hz, a vehicle moves far between two radar scans, and a tracker that starts
every track at zero velocity often fails to connect them. We estimate each vehicle's
velocity from the Doppler signature of a single scan and use it as the initial
velocity of the tracker's motion model.

<p align="center">
  <img src="docs/media/tracking.webp" width="860" alt="Tracking with zero-velocity initialization and with the Doppler prior">
</p>

Code: [`RADAR_Detection/src/radar_det/track/`](RADAR_Detection/src/radar_det/track)

---

## Results

| | Result |
|---|---|
| **Detection** | Doppler undistortion improves detection by up to 2.37 points of mean average precision, measured on two detectors (RaFD and SIRA). |
| **Tracking** | The Doppler velocity prior improves MOTA by 13.68 points over zero-velocity initialization, and reaches 99.7% of the MOTA obtained with ground-truth velocities as the prior. |

The full tables are in the [paper](https://arxiv.org/abs/2609.21000).

---

## Repository layout

| Folder | What it does |
|---|---|
| [`LIDAR_Groundtruth/`](LIDAR_Groundtruth) | Labels Boreas-RT automatically from lidar: a fused ensemble of two fine-tuned detectors, offline tracking, continuous-time trajectory refinement, and transfer of the resulting boxes into each radar scan. |
| [`RADAR_Detection/`](RADAR_Detection) | Trains and evaluates radar detectors (RaFD, SIRA) on those labels, removes the ego-motion Doppler distortion from radar scans, and tracks radar detections with a velocity prior measured from the Doppler signal. |

Each folder has its own README with the pipeline, configs, setup and conventions.

## Getting started

```bash
git clone --recursive https://github.com/utiasASRL/spinning-radar-doppler-detection-tracking.git
```

The external repos (MS3D, MCTrack, pyboreas, ct_track, spinning-radar-doppler) are git
submodules. One nested submodule is listed with an SSH address; if the clone stops there
with "Permission denied (publickey)", finish it over HTTPS:

```bash
git -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init --recursive
```

Then follow the two guides in order:

1. **Labelling:** install with
   [`LIDAR_Groundtruth/third_party/README.md`](LIDAR_Groundtruth/third_party/README.md),
   run with [`LIDAR_Groundtruth/README.md`](LIDAR_Groundtruth/README.md).
2. **Radar detection and tracking:**
   [`RADAR_Detection/README.md`](RADAR_Detection/README.md).

## Trained models

The trained lidar and radar models are not hosted publicly. They are available on
request: email the author at ericx.xie@mail.utoronto.ca.

- **Lidar:** the two fine-tuned PV-RCNN++ detectors used for labelling. They derive from
  Waymo-pretrained models, so a request must include proof of Waymo Open Dataset
  registration; the details are in
  [`LIDAR_Groundtruth/third_party/README.md`](LIDAR_Groundtruth/third_party/README.md).
- **Radar:** RaFD and SIRA trained on Boreas-RT, on raw radar images and on
  Doppler-undistorted images.

## Data

The experiments use Boreas-RT and, for evaluating the lidar labels, the annotated
`boreas-objects-v1` sequence; both are read through
[pyboreas](https://github.com/utiasASRL/pyboreas). The detector reproductions in
`RADAR_Detection/third_party` are checked on
[RADIATE](https://github.com/marcelsheeny/radiate_sdk).

## Citation

```bibtex
@article{xie2026doppler,
  title   = {Do Spinning Radar Doppler Velocity Measurements Improve Vehicle Detection and Tracking?},
  author  = {Xie, Eric and Lisus, Daniil and Barfoot, Timothy D.},
  journal = {arXiv preprint arXiv:2609.21000},
  year    = {2026}
}
```

## Acknowledgements

This work builds on [MS3D](https://github.com/darrenjkt/MS3D),
[MCTrack](https://github.com/megvii-research/MCTrack),
[pyboreas](https://github.com/utiasASRL/pyboreas),
[ct_track](https://github.com/utiasASRL/ct_track) and
[spinning-radar-doppler](https://github.com/utiasASRL/spinning-radar-doppler), and
reimplements the detectors of [RaFD](https://arxiv.org/abs/2509.16261) and
[SIRA](https://arxiv.org/abs/2411.02220).

## License

MIT, see [`LICENSE`](LICENSE). The submodules keep their own licenses.
