# Do Doppler Velocity Measurements Improve Spinning Radar Vehicle Detection and Tracking?

Code for the paper [arXiv:2609.21000](https://arxiv.org/abs/2609.21000). It has two parts:

| Folder | What it does |
|---|---|
| [`LIDAR_Groundtruth/`](LIDAR_Groundtruth) | Labels Boreas-RT automatically from lidar: a fused ensemble of two fine-tuned detectors, offline tracking, continuous-time trajectory refinement, and transfer of the resulting boxes into each radar scan. |
| [`RADAR_Detection/`](RADAR_Detection) | Trains and evaluates radar detectors (RaFD, SIRA) on those labels, removes the ego-motion Doppler distortion from radar scans, and tracks radar detections with a velocity prior measured from the Doppler signal. |

Each folder has its own README with the pipeline, configs, setup and conventions.

## Getting the code

```bash
git clone --recursive https://github.com/utiasASRL/spinning-radar-doppler-detection-tracking.git
```

The external repos (MS3D, MCTrack, pyboreas, ct_track, spinning-radar-doppler) are git
submodules. One nested submodule is listed with an SSH address; if the clone stops there
with "Permission denied (publickey)", finish it over HTTPS:

```bash
git -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init --recursive
```

Installation is described in
[`LIDAR_Groundtruth/third_party/README.md`](LIDAR_Groundtruth/third_party/README.md) and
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

## License

MIT, see [`LICENSE`](LICENSE). The submodules keep their own licenses.
