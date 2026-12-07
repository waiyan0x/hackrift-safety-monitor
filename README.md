# HackRift Safety Monitor

How might we spot potential hazards in shared spaces before they cause harm and help people nearby respond quickly when someone falls?

This HackRift 2026 prototype analyses video from one fixed camera aimed at a marked campus walkway.

![System flow from the live camera to site staff and nearby people](hazard-and-fall-detection-system-flow.png)

## Run locally

Use Node.js 20.19+, 22.12+, or a newer supported release.

```sh
npm ci
npm run dev
```

Open the localhost address Vite prints. The first run downloads and verifies two MediaPipe models. The browser processes webcam footage and local files on the device.

- Select **Camera**, then **Start camera** to monitor live. Use **Enable & test** to enable fall announcements through the device’s speaker.
- Select **Video**, then **Choose video** to test a recording. The alert panel shows the current rule and the experimental model side by side.
- Select **Photo**, then **Choose photo** or drop an image to check the walkway and visible posture. Fall detection requires video.
- Open **Detection area** to configure which part of the frame the app checks for obstructions. After a camera or video alert, use **Download alert CSV** to save event details and clip times.

## What the prototype detects

- **Potential obstruction.** MediaPipe’s EfficientDet-Lite0 detects familiar objects such as chairs, bags, bicycles and vehicles. The app logs a snapshot, camera location and time if an object stays inside the pedestrian zone.
- **Possible fall.** MediaPipe’s Pose Landmarker tracks one person. The rule looks for an upright-to-low transition followed by a sustained low posture and requires visible shoulders, hips and at least one ankle. The app records the event and can play a message asking nearby people to check Walkway A.

The alert log is local to the current page. This version uses a fixed camera view and trained general-purpose models. Tree-specific recognition, multiple-person fall tracking and external alert delivery are future prototype work.

## Custom model experiments

- **Falls.** The experimental local classifier detected 8 of 10 staged falls from one held-out participant and flagged 3 of 10 everyday activities. The live alert rule detected 1 staged fall and flagged 0 everyday activities on that same test. The comparison panel exposes this trade-off while the current rule controls the live speaker. [Training and evaluation](ml/README.md)
- **Traffic cones.** The higher-precision local detector experiment reached 45.9% precision and 37.8% recall on capture sequences held out from training. This result stays in the evaluation report. The app continues to use its existing object detector for walkway alerts. [Hazard evaluation](ml/hazard-evaluation.md)

### Rehearse the demo

Replay Subject 4 [staged fall 04](https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos/blob/5abac7693229900cf80f722e878fbb119211fc1c/Subject%204/Fall/04.mp4) and [everyday activity 09](https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos/blob/5abac7693229900cf80f722e878fbb119211fc1c/Subject%204/ADL/09.mp4) through **Video**. In Chrome, the trained model matched the staged fall while the current rule stayed quiet. Both stayed quiet on the everyday activity clip. Then show the marked walkway changing the result of a still-image check and use **Enable & test** to demonstrate speaker playback. [Dataset attribution](ml/README.md#data-and-attribution)

## Verify

```sh
npm test
npm run build
```

For a demo evaluation, record missed events, false alerts and time to alert on staged positive and negative examples. Use files from different people and camera views to test generalisation.

## HackRift judging rubric

- **Problem & Impact (25%).** Show a specific walkway scenario where an obstruction or a fall could go unnoticed. Compare alert CSV timestamps with the annotated events and count misses and false alerts.
- **Prototype & Technical Execution (25%).** Demo the same on-device detectors on a recorded clip and a live camera. Show that an in-zone obstruction alerts, an out-of-zone object stays quiet, and a possible fall has its own speaker alert.
- **Solution & Innovation (20%).** Show how the pedestrian zone and motion across frames turn detections into different actions for site staff and nearby people.
- **Feasibility & Future Potential (15%).** Start with one fixed camera and one walkway. A still image test helps a site set up and check the view before running a pilot.
- **Demo & Pitch (15%).** Start with a short clip and one expected alert. Show the photo test, the evidence row and the voice message. Explain one case the prototype misses.

[Official HackRift judging criteria](https://hackrift-2026-online.devpost.com/#judging-criteria)
