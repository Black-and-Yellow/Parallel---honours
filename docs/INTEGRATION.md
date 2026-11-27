# Integrated BTP application

`combined-work` builds on the personal BTP submission at `d349159`. It imports the team application under `integrated/` from upstream commit `15b1304`. Both original commit histories are retained.

| Contributor | Work described in the semester report |
| --- | --- |
| Muthuraja S | Scene-adaptive preprocessing, foreground refinement, grid localisation, centroid tracking and work on the Traffic Operations Console |
| Vignesh Balamurugan | STRIDE-R road-use region inference and dominant traffic directions |
| Jaisuriya | Interval-based speed estimation and temporal grid voting for vehicle classes |

STRIDE-R uses YOLOv8n to infer regions and directions. The subsequent traffic processing pass localises and tracks vehicles, estimates speed, assigns vehicle classes and counts crossings aligned with each region's direction. The web app also accepts saved STRIDE results for the same view. The CLI expects a saved result and automatically reads `lane_labels.png` if present beside it.

The F1 score and throughput recorded in the conference paper describe a historical evaluation of the standalone classical method. The integrated demonstrations verify that the team workflow returns a video and counts. Count accuracy, classification accuracy and physical speed error require ground-truth measurements and camera calibration.

- [Original team application at the imported commit](https://github.com/mbvb1312/inteligent_transportation_INTEGRATED/tree/15b1304e36e4f4c272c761fb429fdb10994cdb20)
- [Team app setup and CLI instructions](../integrated/README.md)
