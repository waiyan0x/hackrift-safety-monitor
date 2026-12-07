# HackRift Safety Monitor

How might we spot potential hazards in shared spaces before they cause harm and help people nearby respond quickly when someone falls?

This HackRift 2026 project will analyse live video from a fixed camera and use two alert paths. The first prototype will cover one marked campus walkway.

![System flow from the live camera to site staff and nearby people](hazard-and-fall-detection-system-flow.png)

## Alert paths

- **Potential hazard.** The system checks a visible hazard against the pedestrian zone. If it flags a hazard, site staff receive an image, the camera location and the time so they can inspect the area.
- **Possible fall.** The system looks for a sudden drop followed by the person staying down. An on-site speaker asks nearby people to check on the person and names the location.

## First build

1. Display a webcam feed and mark the monitored walkway on screen.
2. Detect one visible hazard and test whether it overlaps the marked area. Display an alert with a snapshot, location and timestamp.
3. Track body movement across video frames to distinguish a possible fall from sitting, crouching or bending. Play a short local message for a possible fall.
4. Test with staged or prerecorded footage. Report missed events, false alerts and time from the start of each event to its alert.

Start with a prerecorded positive and negative example for each alert path, then run both paths on the live demo camera. Keep scripted demo footage and detector training data out of Git.
