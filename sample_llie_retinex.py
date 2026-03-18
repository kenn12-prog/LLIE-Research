from functools import partial
import os
import argparse
import re
import yaml
import torch
import cv2
import numpy as np
from skimage.io import imsave

from guided_diffusion.unet import create_model
from guided_diffusion.gaussian_diffusion import create_sampler
from util.logger import get_logger

def image_read(path, mode='RGB'):
    img_BGR = cv2.imread(path).astype('float32')
    assert mode in ['RGB', 'GRAY']
    if mode == 'RGB':
        img = cv2.cvtColor(img_BGR, cv2.COLOR_BGR2RGB)
    else:
        img = np.round(cv2.cvtColor(img_BGR, cv2.COLOR_BGR2GRAY))
    return img

def load_yaml(file_path: str) -> dict:
    with open(file_path) as f:
        return yaml.load(f, Loader=yaml.FullLoader)

def natural_key(name: str):
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', name)]

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_config', type=str, default='configs/model_config_imagenet.yaml')
    parser.add_argument('--diffusion_config', type=str, default='configs/diffusion_config_retinex.yaml')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--save_dir', type=str, default='./output_retinex_7')
    parser.add_argument('--input_dir', type=str, default='./input/low_sample')  # 你放低光图的目录
    parser.add_argument('--prior_w', type=float, default=0.12)
    parser.add_argument('--smooth_radius', type=int, default=25)
    parser.add_argument('--retinex_eps', type=float, default=1e-2)
    parser.add_argument('--L_min', type=float, default=0.08)
    parser.add_argument('--gain_max', type=float, default=5.0)
    parser.add_argument('--mix_low', type=float, default=0.9)
    parser.add_argument('--start_retinex_ratio', type=float, default=0.7)
    parser.add_argument('--eta', type=float, default=0.0)
    args = parser.parse_args()

    logger = get_logger()
    device_str = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    logger.info(f"Device: {device_str}")

    model_config = load_yaml(args.model_config)
    diffusion_config = load_yaml(args.diffusion_config)

    model = create_model(**model_config).to(device)
    model.eval()

    sampler = create_sampler(**diffusion_config)
    sample_fn = partial(sampler.p_sample_loop, model=model)

    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(os.path.join(args.save_dir, "recon"), exist_ok=True)
    os.makedirs(os.path.join(args.save_dir, "progress"), exist_ok=True)

    valid_ext = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
    img_list = [
        name for name in os.listdir(args.input_dir)
        if os.path.isfile(os.path.join(args.input_dir, name))
        and os.path.splitext(name)[1].lower() in valid_ext
    ]
    img_list = sorted(img_list, key=natural_key)

    if len(img_list) == 0:
        raise FileNotFoundError(f'No image files found in {args.input_dir}')

    logger.info(f"Input order mode: natural. First image: {img_list[0]}")
    logger.info(f"First 5 images: {img_list[:5]}")
    for i, name in enumerate(img_list):
        path = os.path.join(args.input_dir, name)
        low = image_read(path, mode='RGB') / 255.0  # (H,W,3) [0,1]
        low = low * 2 - 1  # [-1,1]

        # to torch: (1,3,H,W)
        low = torch.FloatTensor(low).permute(2, 0, 1).unsqueeze(0).to(device)

        # crop to be divisible by 32 (和原仓库一致的习惯)
        scale = 32
        _, _, h, w = low.shape
        h = h - h % scale
        w = w - w % scale
        low = low[:, :, :h, :w]

        torch.manual_seed(3407)
        x_start = torch.randn_like(low) # generate random noise image(adding noise)

        logger.info(f"[{i+1}/{len(img_list)}] sampling: {name}")

        with torch.no_grad():
            out = sample_fn(    
                x_start=x_start,
                record=True,
                low=low,
                save_root=args.save_dir,
                img_index=os.path.splitext(name)[0],
                prior_w=args.prior_w,
                smooth_radius=args.smooth_radius,
                eps=args.retinex_eps,
                L_min=args.L_min,
                gain_max=args.gain_max,
                mix_low=args.mix_low,
                start_retinex_ratio=args.start_retinex_ratio,
                eta=args.eta,
            )

        out = out.detach().cpu().clamp(-1, 1)
        out = ((out + 1) * 0.5 * 255.0).byte().squeeze(0).permute(1, 2, 0).numpy()
        imsave(os.path.join(args.save_dir, "recon", name), out)
