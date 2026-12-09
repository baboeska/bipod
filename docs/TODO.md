# To do and bugs and speculative:


# Live

Meshcore/Reticulum notifications per camera, exclusions, inclusions, etc. Ideally time schedule. Get time from meshtastic/meshcore gps?

Choice of jpg or video, OR jpg and video recording of tracked objects to folder, with jpeg grabbed at camera resolution at highest confidence of track. Burst mode?

Improve reliability, known glitch re changing camera resolution on the fly. Once a model starts churning just let it churn at that res. If camera output res changed, restart bipod-live after. Unattended operation. Double check inference engine restart criteria and filters re input.

Think about junk filter.

Timelapse storage size limit stops video event detecton? Logical due to HDD limit being hit.

Ensure auto deletion of old data is working and surgical. Should be fine so long as bipod server has rtc or ntp. Irrelevant edge case re no rtc, don't use nvr software without good time keeping unless you have no other option in which case Linux is safer than Windows and if you use Windows and need a new bios battery for RTC buy it and install it.

Cloud storage upload caapacity for detections etc, perhaps a bandwidth limited text or peak confidence snapshot mode.

Fix self-test failure on synthetic junk frame, not an actual problem just looks nicer.

Email/SMS/Telegram/Signal notifications of object detection?


## Bipod Image

Feature complete for now. Advice: If used for evidentiary purposes please find original pre-processed file and supply that.

Readme


## Bipod Video

Feature complete for now

Readme


## BackEnds

Add Direct_ML and Vulkan and maybe ROCM for AMD and rare gpu support.

Add Google Coral support?
