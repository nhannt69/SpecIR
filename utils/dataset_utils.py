import os
import random
import copy
from PIL import Image
import numpy as np

from torch.utils.data import Dataset
from torchvision.transforms import ToPILImage, Compose, RandomCrop, ToTensor
import torch

from utils.image_utils import random_augmentation, crop_img
from utils.degradation_utils import Degradation

    
class PromptTrainDataset(Dataset):
    def __init__(self, args):
        super(PromptTrainDataset, self).__init__()
        self.args = args
        self.rs_ids = []
        self.hazy_ids = []
        self.D = Degradation(args)
        self.de_temp = 0
        self.de_type = self.args.de_type
        print(self.de_type)

        # 5/6 = five-degradation protocol of IDR / AdaIR / MoCE-IR (GoPro deblurring, LOL low-light enhancement)
        self.de_dict = {'denoise_15': 0, 'denoise_25': 1, 'denoise_50': 2, 'derain': 3, 'dehaze': 4,
                        'deblur': 5, 'enhance': 6}
        self.deblur_ids = []
        self.enhance_ids = []

        self._init_ids()
        self._merge_ids()

        self.crop_transform = Compose([
            ToPILImage(),
            RandomCrop(args.patch_size),
        ])

        self.toTensor = ToTensor()

    def _init_ids(self):
        if 'denoise_15' in self.de_type or 'denoise_25' in self.de_type or 'denoise_50' in self.de_type:
            self._init_clean_ids()
        if 'derain' in self.de_type:
            self._init_rs_ids()
        if 'dehaze' in self.de_type:
            self._init_hazy_ids()
        if 'deblur' in self.de_type:
            self._init_deblur_ids()
        if 'enhance' in self.de_type:
            self._init_enhance_ids()

        random.shuffle(self.de_type)

    def _init_clean_ids(self):
        IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp')
        clean_ids = []
        # Recursively scan denoise_dir for all image files (supports BSD400/WaterlooED subdirs)
        for root, _, files in os.walk(self.args.denoise_dir):
            for fname in sorted(files):
                if fname.lower().endswith(IMG_EXTS):
                    clean_ids.append(os.path.join(root, fname))

        max_imgs = getattr(self.args, 'denoise_max_imgs', -1)
        if max_imgs > 0:
            random.shuffle(clean_ids)
            clean_ids = clean_ids[:max_imgs]

        if 'denoise_15' in self.de_type:
            self.s15_ids = [{"clean_id": x,"de_type":0} for x in clean_ids]
            self.s15_ids = self.s15_ids * 3
            random.shuffle(self.s15_ids)
            self.s15_counter = 0
        if 'denoise_25' in self.de_type:
            self.s25_ids = [{"clean_id": x,"de_type":1} for x in clean_ids]
            self.s25_ids = self.s25_ids * 3
            random.shuffle(self.s25_ids)
            self.s25_counter = 0
        if 'denoise_50' in self.de_type:
            self.s50_ids = [{"clean_id": x,"de_type":2} for x in clean_ids]
            self.s50_ids = self.s50_ids * 3
            random.shuffle(self.s50_ids)
            self.s50_counter = 0

        self.num_clean = len(clean_ids)
        print("Total Denoise Ids : {}".format(self.num_clean))

    def _init_hazy_ids(self):
        IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp')
        # Support two naming conventions: hazy/GT (local) or synthetic/original (RESIDE ITS server)
        hazy_dir = None
        for subdir in ('hazy', 'synthetic'):
            candidate = os.path.join(self.args.dehaze_dir, subdir)
            if os.path.isdir(candidate):
                hazy_dir = candidate
                break
        if hazy_dir is None:
            raise FileNotFoundError(
                f"Dehaze hazy dir not found under {self.args.dehaze_dir} "
                f"(tried: hazy/, synthetic/)"
            )
        temp_ids = sorted([
            os.path.join(hazy_dir, f) for f in os.listdir(hazy_dir)
            if f.lower().endswith(IMG_EXTS)
        ])

        max_imgs = getattr(self.args, 'dehaze_max_imgs', -1)
        if max_imgs > 0:
            random.shuffle(temp_ids)
            temp_ids = temp_ids[:max_imgs]

        self.hazy_ids = [{"clean_id": x, "de_type": 4} for x in temp_ids]

        self.hazy_counter = 0
        self.num_hazy = len(self.hazy_ids)
        print("Total Hazy Ids : {}".format(self.num_hazy))

    def _init_rs_ids(self):
        IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp')
        rainy_dir = os.path.join(self.args.derain_dir, 'rainy')
        temp_ids = sorted([
            os.path.join(rainy_dir, f) for f in os.listdir(rainy_dir)
            if f.lower().endswith(IMG_EXTS)
        ])
        self.rs_ids = [{"clean_id":x,"de_type":3} for x in temp_ids]
        repeat = getattr(self.args, 'rain_repeat', 120)
        self.rs_ids = self.rs_ids * repeat

        self.rl_counter = 0
        self.num_rl = len(self.rs_ids)
        print("Total Rainy Ids : {}".format(self.num_rl))
    

    @staticmethod
    def _paired_files(root, deg_names, gt_names):
        """(degraded, clean) path pairs below `root`. Accepts the flat AdaIR layout root/<deg>/x.png + root/<gt>/x.png
        and the original nested layouts (GoPro: root/GOPR*/blur/x.png + .../sharp/x.png; LOL: root/low + root/high)."""
        exts = ('.png', '.jpg', '.jpeg', '.bmp')
        pairs = []
        for dirpath, _, files in os.walk(root):
            leaf = os.path.basename(dirpath)
            if leaf not in deg_names:
                continue
            for gname in gt_names:
                gdir = os.path.join(os.path.dirname(dirpath), gname)
                if os.path.isdir(gdir):
                    break
            else:
                continue
            for f in sorted(files):
                if f.lower().endswith(exts) and os.path.isfile(os.path.join(gdir, f)):
                    pairs.append((os.path.join(dirpath, f), os.path.join(gdir, f)))
        return pairs

    def _init_deblur_ids(self):
        pairs = self._paired_files(self.args.deblur_dir, ('blur',), ('sharp',))
        assert pairs, f'no GoPro blur/sharp pairs found below {self.args.deblur_dir}'
        repeat = getattr(self.args, 'deblur_repeat', 5)
        self.deblur_ids = [{"clean_id": s, "degrad_id": b, "de_type": 5} for b, s in pairs] * repeat
        print("Total Blur Ids : {} ({} pairs x {})".format(len(self.deblur_ids), len(pairs), repeat))

    def _init_enhance_ids(self):
        pairs = self._paired_files(self.args.enhance_dir, ('low',), ('gt', 'high'))
        assert pairs, f'no LOL low/gt pairs found below {self.args.enhance_dir}'
        repeat = getattr(self.args, 'enhance_repeat', 20)
        self.enhance_ids = [{"clean_id": g, "degrad_id": l, "de_type": 6} for l, g in pairs] * repeat
        print("Total Enhance Ids : {} ({} pairs x {})".format(len(self.enhance_ids), len(pairs), repeat))

    def _crop_patch(self, img_1, img_2):
        H = img_1.shape[0]
        W = img_1.shape[1]
        ind_H = random.randint(0, H - self.args.patch_size)
        ind_W = random.randint(0, W - self.args.patch_size)

        patch_1 = img_1[ind_H:ind_H + self.args.patch_size, ind_W:ind_W + self.args.patch_size]
        patch_2 = img_2[ind_H:ind_H + self.args.patch_size, ind_W:ind_W + self.args.patch_size]

        return patch_1, patch_2

    def _get_gt_name(self, rainy_name):
        gt_name = rainy_name.split("rainy")[0] + 'gt/norain-' + rainy_name.split('rain-')[-1]
        return gt_name

    def _get_nonhazy_name(self, hazy_name):
        # Supports two layouts:
        #   local : .../hazy/{id}_{A}_{beta}.jpg  ->  .../GT/{id}.jpg
        #   server: .../synthetic/{id}_{A}_{beta}.jpg  ->  .../original/{id}.jpg|png
        base_dir = os.path.dirname(hazy_name)
        img_id   = os.path.basename(hazy_name).split('_')[0]
        for src, dst in [('hazy', 'GT'), ('synthetic', 'original')]:
            if os.path.basename(base_dir) == src:
                gt_dir = os.path.join(os.path.dirname(base_dir), dst)
                for ext in ('.jpg', '.png'):
                    candidate = os.path.join(gt_dir, img_id + ext)
                    if os.path.exists(candidate):
                        return candidate
        # fallback
        gt_dir = base_dir.replace('hazy', 'GT').replace('synthetic', 'original')
        return os.path.join(gt_dir, img_id + '.jpg')

    def _merge_ids(self):
        self.sample_ids = []
        if "denoise_15" in self.de_type:
            self.sample_ids += self.s15_ids
            self.sample_ids += self.s25_ids
            self.sample_ids += self.s50_ids
        if "derain" in self.de_type:
            self.sample_ids+= self.rs_ids
        
        if "dehaze" in self.de_type:
            self.sample_ids += self.hazy_ids
        if "deblur" in self.de_type:
            self.sample_ids += self.deblur_ids
        if "enhance" in self.de_type:
            self.sample_ids += self.enhance_ids
        print(len(self.sample_ids))

    def __getitem__(self, idx):
        sample = self.sample_ids[idx]
        de_id = sample["de_type"]

        if de_id < 3:
            if de_id == 0:
                clean_id = sample["clean_id"]
            elif de_id == 1:
                clean_id = sample["clean_id"]
            elif de_id == 2:
                clean_id = sample["clean_id"]

            clean_img = crop_img(np.array(Image.open(clean_id).convert('RGB')), base=16)
            clean_patch = self.crop_transform(clean_img)
            clean_patch= np.array(clean_patch)

            clean_name = clean_id.split("/")[-1].split('.')[0]

            clean_patch = random_augmentation(clean_patch)[0]

            degrad_patch = self.D.single_degrade(clean_patch, de_id)
        else:
            if de_id == 3:
                # Rain Streak Removal
                degrad_img = crop_img(np.array(Image.open(sample["clean_id"]).convert('RGB')), base=16)
                clean_name = self._get_gt_name(sample["clean_id"])
                clean_img = crop_img(np.array(Image.open(clean_name).convert('RGB')), base=16)
            elif de_id == 4:
                # Dehazing (O-HAZE)
                degrad_img = crop_img(np.array(Image.open(sample["clean_id"]).convert('RGB')), base=16)
                clean_name = self._get_nonhazy_name(sample["clean_id"])
                clean_img = crop_img(np.array(Image.open(clean_name).convert('RGB')), base=16)
            elif de_id in (5, 6):
                # 5: GoPro deblurring, 6: LOL low-light enhancement (paired files resolved at init)
                degrad_img = crop_img(np.array(Image.open(sample["degrad_id"]).convert('RGB')), base=16)
                clean_name = sample["clean_id"]
                clean_img = crop_img(np.array(Image.open(clean_name).convert('RGB')), base=16)

            degrad_patch, clean_patch = random_augmentation(*self._crop_patch(degrad_img, clean_img))

        clean_patch = self.toTensor(clean_patch)
        degrad_patch = self.toTensor(degrad_patch)


        return [clean_name, de_id], degrad_patch, clean_patch

    def __len__(self):
        return len(self.sample_ids)


class DenoiseTestDataset(Dataset):
    """
    Supports two dataset layouts:
      BSD68-style : denoise_dir/original/ (clean) + denoise_dir/noise{sigma}/ (pre-computed noisy)
      Urban100-style: denoise_dir/ (flat clean images, Gaussian noise added at runtime)
    Pass denoise_dir explicitly to override args.denoise_path.
    """

    _IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp')

    def __init__(self, args, denoise_dir=None):
        super(DenoiseTestDataset, self).__init__()
        self.args = args
        self.denoise_dir = denoise_dir if denoise_dir is not None else args.denoise_path
        self.sigma = 15
        self.clean_ids = []
        self.noisy_ids_map = {}   # sigma (int) -> sorted list of pre-computed noisy paths
        self.use_precomputed = False
        self._init_ids()
        self.toTensor = ToTensor()

    def _is_img(self, fname):
        return fname.lower().endswith(self._IMG_EXTS)

    def _init_ids(self):
        orig_dir = os.path.join(self.denoise_dir, 'original')
        if os.path.isdir(orig_dir):
            self.clean_ids = sorted([
                os.path.join(orig_dir, f) for f in os.listdir(orig_dir) if self._is_img(f)
            ])
        else:
            self.clean_ids = sorted([
                os.path.join(self.denoise_dir, f)
                for f in os.listdir(self.denoise_dir) if self._is_img(f)
            ])
        self.use_precomputed = False
        self.num_clean = len(self.clean_ids)
        print(f"[DenoiseTestDataset] {self.denoise_dir}: {self.num_clean} images, runtime noise")

    def _add_gaussian_noise(self, clean_patch):
        noise = np.random.randn(*clean_patch.shape)
        noisy_patch = np.clip(clean_patch + noise * self.sigma, 0, 255).astype(np.uint8)
        return noisy_patch, clean_patch

    def set_sigma(self, sigma):
        self.sigma = sigma

    def __getitem__(self, idx):
        clean_img  = crop_img(np.array(Image.open(self.clean_ids[idx]).convert('RGB')), base=16)
        clean_name = os.path.splitext(os.path.basename(self.clean_ids[idx]))[0]

        if self.use_precomputed and self.sigma in self.noisy_ids_map:
            noisy_path = self.noisy_ids_map[self.sigma][idx]
            noisy_img  = crop_img(np.array(Image.open(noisy_path).convert('RGB')), base=16)
        else:
            rng_state = np.random.get_state()
            np.random.seed(idx * 1000 + self.sigma)
            noisy_img, _ = self._add_gaussian_noise(clean_img)
            np.random.set_state(rng_state)

        clean_img = self.toTensor(clean_img)
        noisy_img = self.toTensor(noisy_img)
        return [clean_name], noisy_img, clean_img

    def __len__(self):
        return self.num_clean


class DerainDehazeDataset(Dataset):
    def __init__(self, args, task="derain",addnoise = False,sigma = None):
        super(DerainDehazeDataset, self).__init__()
        self.ids = []
        self.task_idx = 0
        self.args = args

        self.task_dict = {'derain': 0, 'dehaze': 1, 'deblur': 2, 'enhance': 3}
        self.toTensor = ToTensor()
        self.addnoise = addnoise
        self.sigma = sigma

        self.set_dataset(task)
    def _add_gaussian_noise(self, clean_patch):
        noise = np.random.randn(*clean_patch.shape)
        noisy_patch = np.clip(clean_patch + noise * self.sigma, 0, 255).astype(np.uint8)
        return noisy_patch, clean_patch

    def _init_input_ids(self):
        if self.task_idx == 0:
            self.ids = []
            name_list = os.listdir(self.args.derain_path + 'input/')
            # print(name_list)
            print(self.args.derain_path)
            self.ids += [self.args.derain_path + 'input/' + id_ for id_ in name_list]
        elif self.task_idx == 1:
            self.ids = []
            name_list = os.listdir(self.args.dehaze_path + 'input/')
            self.ids += [self.args.dehaze_path + 'input/' + id_ for id_ in name_list]
            print(self.args.dehaze_path)
        elif self.task_idx in (2, 3):
            # GoPro / LOL test sets: AdaIR layout <path>/input/x.png + <path>/target/x.png, or the original trees
            # (GoPro test/GOPR*/{blur,sharp}, LOL eval15/{low,high}) found by walking <path>
            root = self.args.gopro_path if self.task_idx == 2 else self.args.lol_path
            self.root, self.gt_map = root, {}
            if os.path.isdir(os.path.join(root, 'input')):
                name_list = sorted(os.listdir(os.path.join(root, 'input')))
                self.ids = [os.path.join(root, 'input', id_) for id_ in name_list]
            else:
                deg, gt = (('blur',), ('sharp',)) if self.task_idx == 2 else (('low',), ('high', 'gt'))
                pairs = PromptTrainDataset._paired_files(root, deg, gt)
                assert pairs, f'no test pairs found below {root} (expected input/+target/ or {deg[0]}/+{gt[0]}/ subfolders)'
                self.ids = [d for d, _ in pairs]
                self.gt_map = dict(pairs)
            print(root, len(self.ids), 'images')

        self.length = len(self.ids)

    def _get_gt_path(self, degraded_name):
        if self.task_idx == 0:
            # Rain100L: input/Rain (1).png -> target/Rain (1).png
            gt_name = degraded_name.replace("input", "target")
        elif self.task_idx == 1:
            # SOTS-outdoor: input/{id}_{A}_{beta}.jpg -> target/{id}.png
            # e.g. input/1831_0.8_0.16.jpg -> target/1831.png
            target_dir = os.path.dirname(degraded_name).replace('input', 'target')
            img_id     = os.path.basename(degraded_name).split('_')[0]
            gt_name    = os.path.join(target_dir, img_id + '.png')
        else:
            # GoPro / LOL: pair found by the walker, or the same file name under target/
            gt_name = getattr(self, 'gt_map', {}).get(degraded_name) or \
                os.path.join(os.path.dirname(os.path.dirname(degraded_name)), 'target', os.path.basename(degraded_name))
        return gt_name

    def _image_name(self, degraded_path):
        """Name used for per-image rows / saved outputs. Nested GoPro sequences repeat file names (000047.png in
        every GOPR* folder), so for walked test sets the name includes the relative path."""
        if getattr(self, 'gt_map', None):
            rel = os.path.relpath(degraded_path, self.root)
            return os.path.splitext(rel)[0].replace(os.sep, '_').replace('/', '_')
        return degraded_path.split('/')[-1][:-4]

    def set_dataset(self, task):
        self.task_idx = self.task_dict[task]
        self._init_input_ids()

    def __getitem__(self, idx):
        degraded_path = self.ids[idx]
        clean_path = self._get_gt_path(degraded_path)

        degraded_img = crop_img(np.array(Image.open(degraded_path).convert('RGB')), base=16)
        if self.addnoise:
            degraded_img,_ = self._add_gaussian_noise(degraded_img)
        clean_img = crop_img(np.array(Image.open(clean_path).convert('RGB')), base=16)

        clean_img, degraded_img = self.toTensor(clean_img), self.toTensor(degraded_img)
        degraded_name = self._image_name(degraded_path)

        return [degraded_name], degraded_img, clean_img

    def __len__(self):
        return self.length


class CDD11Dataset(Dataset):
    """CDD11 test dataset.

    Layout: cdd11_root/{degradation}/{stem}.png  (degraded)
            cdd11_root/clear/{stem}.png           (GT)

    The 11 degradation folder names are exactly those in DEGRADATIONS below.
    """

    DEGRADATIONS = [
        'rain', 'low', 'snow', 'haze', 'low_haze', 'rain_haze', 'snow_haze',
        'low_rain', 'low_snow', 'low_haze', 'low_haze_rain', 'low_haze_snow'
    ]
    _IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp')

    def __init__(self, cdd11_root: str, degradation: str):
        super().__init__()
        self.degrad_dir = os.path.join(cdd11_root, degradation)
        self.clear_dir  = os.path.join(cdd11_root, 'clear')
        self.ids = sorted(
            f for f in os.listdir(self.degrad_dir)
            if f.lower().endswith(self._IMG_EXTS)
        )
        self.toTensor = ToTensor()

    def __getitem__(self, idx):
        fname      = self.ids[idx]
        stem       = os.path.splitext(fname)[0]
        degrad_img = crop_img(np.array(Image.open(os.path.join(self.degrad_dir, fname)).convert('RGB')), base=16)
        clean_img  = crop_img(np.array(Image.open(os.path.join(self.clear_dir,  fname)).convert('RGB')), base=16)
        return [stem], self.toTensor(degrad_img), self.toTensor(clean_img)

    def __len__(self):
        return len(self.ids)


class TestSpecificDataset(Dataset):
    def __init__(self, args):
        super(TestSpecificDataset, self).__init__()
        self.args = args
        self.degraded_ids = []
        self._init_clean_ids(args.test_path)

        self.toTensor = ToTensor()

    def _init_clean_ids(self, root):
        extensions = ['jpg', 'JPG', 'png', 'PNG', 'jpeg', 'JPEG', 'bmp', 'BMP']
        if os.path.isdir(root):
            name_list = []
            for image_file in os.listdir(root):
                if any([image_file.endswith(ext) for ext in extensions]):
                    name_list.append(image_file)
            if len(name_list) == 0:
                raise Exception('The input directory does not contain any image files')
            self.degraded_ids += [root + id_ for id_ in name_list]
        else:
            if any([root.endswith(ext) for ext in extensions]):
                name_list = [root]
            else:
                raise Exception('Please pass an Image file')
            self.degraded_ids = name_list
        print("Total Images : {}".format(name_list))

        self.num_img = len(self.degraded_ids)

    def __getitem__(self, idx):
        degraded_img = crop_img(np.array(Image.open(self.degraded_ids[idx]).convert('RGB')), base=16)
        name = self.degraded_ids[idx].split('/')[-1][:-4]

        degraded_img = self.toTensor(degraded_img)

        return [name], degraded_img

    def __len__(self):
        return self.num_img
    
