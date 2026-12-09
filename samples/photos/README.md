# Photo test fixtures

Open Safety Monitor, select **Photo**, and choose one of these images. The results below were observed in Chrome with the current model. Each image tests a single-frame obstruction check. Fall detection uses motion from a video or live camera.

## Existing demo photos

- [Truck](color-obstruction-truck.jpg) — Possible obstruction, truck (64%). “Take the Luggage Out of Rental Car” by Old Shoe Woman (Judy Baxter), COCO val2017 image `000000009891`. Original image bytes. [Source photo](https://www.flickr.com/photos/judybaxter/3057687916/) · [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/)
- [Chair](obstruction-chair.jpg) — Possible obstruction, chair (68%). COCO val2017 image `000000228144`, resized and padded for the demo. The dataset lists the original Flickr photo ID `9678757658`. [Source photo](https://images.cocodataset.org/val2017/000000228144.jpg) · [Original Flickr record](https://www.flickr.com/photo.gne?id=9678757658) · [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)

## Additional test photos

- [Traffic cone in a field capture](rod-traffic-cone.jpg) — Possible obstruction, traffic cone (87%). This unchanged JPEG is by the Real-time Obstacle Detector Team, published as `IMG_19912.jpg` and matched to the authors’ field annotation `IMG_2341`. [Source photo](https://huggingface.co/datasets/Abtinz/Obstacle-Detection-Dataset-YOLO/blob/103b38ccb6c80be269e5c7288e63b828d6f54e0b/test/images/IMG_19912.jpg) · [MIT notice](ROD-LICENSE.txt)
- [Clear indoor corridor](itlp-clear-corridor.png) — No recognised obstruction. Unchanged back-camera frame from the ITLP Campus Indoor dataset by Melekhin et al. and the Open Place Recognition project. [Source frame](https://huggingface.co/datasets/OPR-Project/ITLP-Campus-Indoor/blob/f09082837e285d2c2ab21896fd966a97ccd390fc/01_2023-11-09-twilight/floor_3/back_cam/1699539559170114568.png) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- [Bicycle](synthetic-bicycle-walkway.jpg) — Possible obstruction, bicycle (74%). ImageGen fixture of a teal bicycle partly across a covered walkway.
- [Clear walkway](synthetic-clear-walkway.jpg) — No recognised obstruction. ImageGen fixture of an empty covered walkway.
- [Traffic cone on a walkway](synthetic-traffic-cone-walkway.jpg) — Known miss. Chrome returned no recognised obstruction even though an orange cone is visible. ImageGen fixture of a foreground cone in a covered walkway.
