import argparse
import time
import numpy as np
import torch

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils


def parse_config():
    parser = argparse.ArgumentParser(description='Measure inference time for OpenPCDet models')
    parser.add_argument('--cfg_file', type=str, required=True, help='config file')
    parser.add_argument('--ckpt', type=str, required=True, help='checkpoint file')
    parser.add_argument('--batch_size', type=int, default=1, help='batch size')
    parser.add_argument('--workers', type=int, default=2, help='num workers')
    parser.add_argument('--warmup', type=int, default=20, help='warm-up iterations')
    parser.add_argument('--measure_iters', type=int, default=100, help='measured iterations')
    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    return args, cfg


def main():
    args, cfg_local = parse_config()
    logger = common_utils.create_logger()

    dataset, dataloader, _ = build_dataloader(
        dataset_cfg=cfg_local.DATA_CONFIG,
        class_names=cfg_local.CLASS_NAMES,
        batch_size=args.batch_size,
        dist=False,
        workers=args.workers,
        logger=logger,
        training=False
    )

    model = build_network(
        model_cfg=cfg_local.MODEL,
        num_class=len(cfg_local.CLASS_NAMES),
        dataset=dataset
    )
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=False)
    model.cuda()
    model.eval()

    logger.info('Starting inference timing...')
    time_list = []

    with torch.no_grad():
        data_iter = iter(dataloader)
        total_iters = args.warmup + args.measure_iters

        for i in range(total_iters):
            try:
                batch_dict = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch_dict = next(data_iter)

            load_data_to_gpu(batch_dict)

            torch.cuda.synchronize()
            start = time.time()

            _ = model(batch_dict)

            torch.cuda.synchronize()
            end = time.time()

            if i >= args.warmup:
                time_list.append((end - start) * 1000.0)  # ms

    avg_ms = float(np.mean(time_list))
    std_ms = float(np.std(time_list))
    fps = 1000.0 / avg_ms

    logger.info('================ Efficiency Result ================')
    logger.info(f'Average inference time: {avg_ms:.3f} ms/frame')
    logger.info(f'Standard deviation:    {std_ms:.3f} ms')
    logger.info(f'FPS:                   {fps:.2f}')
    logger.info('===================================================')


if __name__ == '__main__':
    main()