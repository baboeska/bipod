# To do and bugs:

## All

Ensure auto loading of most likely models user has available based on users hardware, os, etc, and included installers, if user does not supply model prompt.

For now, read bipod-config.yaml for a pointer there.


## Bipod Image

Feature complete for now


## Bipod Video

Improved logging

UTC time zone?


# Live

UTC time zone?

Meshcore/Reticulum notifications per camera, exclusions, inclusions, etc. Ideally time schedule.

Choice of jpg or video, OR jpg and video recording of tracked objects to folder, with jpeg grabbed at camera resolution at highest confidence of track. Burst mode?

Improve reliability, known glitch re changing camera resolution on the fly. Once a model starts churning just let it churn at that res. Unattended operation.

Think about junk filter.

Timelapse size limit stops video event detecton

# Done

All apps now load model data from bipod-config.yaml unless user overrides with -m "model" flag.
