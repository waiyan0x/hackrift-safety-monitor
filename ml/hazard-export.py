"""Export a fine-tuned SSDLite cone detector and verify ONNX output parity."""

import argparse
import runpy
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
from PIL import Image


TRANSLATION = runpy.run_path(str(Path(__file__).with_name('hazard-transfer.py')))
SIZE = TRANSLATION['SIZE']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('coco_checkpoint', type=Path)
    parser.add_argument('checkpoint', type=Path, help='Fine-tuned weights from hazard-transfer.py')
    parser.add_argument('output', type=Path)
    parser.add_argument('--image', type=Path, help='Optional real image for the parity check')
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = TRANSLATION['create_model'](args.coco_checkpoint)
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True))
    runner = TRANSLATION['BestCone'](model, TRANSLATION['make_anchors'](model)).eval()

    if args.image:
        with Image.open(args.image) as image:
            rgb = image.convert('RGB').resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        sample = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).unsqueeze(0).float()
    else:
        sample = torch.full((1, 3, SIZE, SIZE), 127.0)

    with torch.inference_mode():
        expected = runner(sample)
        torch.onnx.export(
            runner, (sample,), str(args.output), opset_version=17, dynamo=False,
            input_names=['pixels'], output_names=['scores', 'boxes'],
        )

    onnx.checker.check_model(str(args.output))
    session = onnxruntime.InferenceSession(str(args.output), providers=['CPUExecutionProvider'])
    actual = session.run(['scores', 'boxes'], {'pixels': sample.numpy()})
    for name, reference, exported in zip(('scores', 'boxes'), expected, actual):
        np.testing.assert_allclose(reference.numpy(), exported, rtol=1e-4, atol=1e-5, err_msg=name)
    print(f'ONNX parity confirmed ({args.output.stat().st_size:,} bytes)')
    print(f'score={actual[0][0]:.4f} box={actual[1][0].tolist()}')


if __name__ == '__main__':
    main()
