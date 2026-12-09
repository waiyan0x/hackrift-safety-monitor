# HackRift Safety Monitor

How might we spot potential hazards in shared spaces before they cause harm and help people nearby respond quickly when someone falls?

This HackRift 2026 prototype analyses the full view of a campus walkway from a camera, video or photo.

![System flow from the live camera to site staff and nearby people](hazard-and-fall-detection-system-flow.png)

## Run locally

Use Node.js 20.19+, 22.12+, or a newer supported release.

```sh
npm ci
npm run dev
```

Open the localhost address Vite prints. The first run downloads and verifies two MediaPipe models. The browser processes webcam footage and local files on the device.

- Select **Camera**, then **Start camera** to monitor live. Use **Enable & test** to enable and test fall announcements on the device’s speaker.
- Select **Video**, then **Choose video** to test a recording. Possible obstructions and falls appear in the alert log with times from the clip. [Download test videos](samples/videos/)
- Select **Photo**, then **Choose photo** or drop an image to check the walkway and visible posture. Fall detection requires video. [Download test photos](samples/photos/)
- Open **Model accuracy** to compare the detectors on held-out test sets.
- After a camera or video alert, use **Download alert CSV** to save event details and clip times.

## What the prototype detects

- **Potential obstruction.** MediaPipe’s EfficientDet-Lite0 checks the full frame for objects such as chairs, bags, bicycles and vehicles. A fine-tuned SSDLite model adds traffic cones in Camera, Video and Photo. Camera and Video log an alert after an object stays visible across consecutive frames.
- **Possible fall.** Camera and Video use V3 to assess a 2.4-second sequence of MediaPipe pose landmarks for signs such as coordinated descent and sustained low posture. Both modes record a possible fall in the alert log. Camera can also ask nearby people to check Walkway A when the speaker is enabled.

The alert log is local to the current page. This version uses a fixed camera view and tracks one person. Possible fall alerts are prompts to check the scene. The prototype can miss events or raise false alerts, and performance in live campus use is still unmeasured. Tree-specific recognition, multiple-person fall tracking and external alert delivery are future prototype work.

## Model evaluation

- **Falls.** In staged pose replay, the app’s V3 alert logic detected 16 of 24 falls and raised 22 false alerts on 34 daily activities from the additional UR Fall set. The Model accuracy page shows the replay results for each test set. [Training and evaluation](ml/README.md#v3-temporal-model)
- **Traffic cones.** On 186 held-out photos, the fine-tuned detector running in Chrome found 39 of 45 labelled cones and produced 4 false detections (90.7% precision and 86.7% recall). This measures cone recognition on photos. [Hazard evaluation](ml/hazard-evaluation.md)

### Rehearse the demo

Open the [staged fall](samples/videos/fall-detection-color.mp4) and [daily activity](samples/videos/daily-activity.mp4) clips in **Video**. In the Chrome demo check, the color clip produced a possible-fall alert and the daily-activity clip did not produce a fall alert. Use the alert log or CSV to check the clip time, then use **Photo** to look at an obstruction and **Enable & test** in **Camera** to check the local speaker. [Dataset attribution](ml/README.md#data-and-attribution)

## Verify

```sh
npm test
npm run build
```

For a demo evaluation, record missed events, false alerts and time to alert on staged positive and negative examples. Use files from different people and camera views to test generalisation.

## HackRift judging rubric

- **Problem & Impact (25%).** Show a specific walkway scenario where an obstruction or a fall could go unnoticed. Compare alert CSV timestamps with the annotated events and count misses and false alerts.
- **Prototype & Technical Execution (25%).** Demo the same on-device detectors on a recorded clip and a live camera. Show an obstruction near the edge of the frame and a possible fall with its own speaker alert.
- **Solution & Innovation (20%).** Show how object detection and body movement produce different alerts for site staff and nearby people.
- **Feasibility & Future Potential (15%).** Start with one fixed camera and one walkway. A still image test helps a site set up and check the view before running a pilot.
- **Demo & Pitch (15%).** Start with a short clip and one expected alert. Show the photo test, the evidence row and the voice message. Explain one case the prototype misses.

[Official HackRift judging criteria](https://hackrift-2026-online.devpost.com/#judging-criteria)
