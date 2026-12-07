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

1. Select **Start camera** or choose a local video with **Use a video**.
2. Open **Pedestrian zone** and position the dashed box over the walkway.
3. Choose **Enable & test** to enable voice alerts through the device’s speaker. Automatic announcements are limited to the live camera.
4. Use **Try sample alerts** to preview the log and review controls. The app labels those entries as samples.

## What the prototype detects

- **Potential obstruction.** MediaPipe’s EfficientDet-Lite0 detects familiar objects such as chairs, bags, bicycles and vehicles. The app logs a snapshot, camera location and time if an object stays inside the pedestrian zone.
- **Possible fall.** MediaPipe’s Pose Landmarker tracks one person. The rule looks for an upright-to-low transition followed by a sustained low posture and requires visible shoulders, hips and at least one ankle. The app records the event and can play a message asking nearby people to check Walkway A.

The alert log is local to the current page. This version uses a fixed camera view and trained general-purpose models. Tree-specific recognition, multiple-person fall tracking and external alert delivery are future prototype work.

## Verify

```sh
npm test
npm run build
```

For a demo evaluation, record missed events, false alerts and time to alert on staged positive and negative examples. Use files from different people and camera views to test generalisation.
