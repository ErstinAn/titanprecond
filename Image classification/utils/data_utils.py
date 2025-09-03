import os
import torch
import tensorflow_datasets as tfds
from torch.utils.data import Dataloader, IterableDataset
from torchvision import datasets, transforms

# DDP global variables
N_GPUS = torch.cuda.device_count() if torch.cuda.is_available() else 1
RANK = int(os.environ.get('RANK', 0))
USE_PYTORCH_DDP = N_GPUS > 1

IMG_MEAN_IMAGENET_V2 = [0.485 * 255, 0.456 * 255, 0.406 * 255]
IMG_STD_IMAGENET_V2 = [0.229 * 255, 0.224 * 255, 0.225 * 255]

IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]
RESIZE_SIZE = 256
CENTER_CROP_SIZE = 224

def shared_np(batch: dict, num_devices: int):
    batch_size = batch['inputs'].shape[0]
    per_device_batch_size = batch_size // num_devices
    batch['inputs'] = batch['inputs'].reshape(
        (num_devices, per_device_batch_size, *batch['inputs'].shape[1:]))
    batch['targets'] = batch['targets'].reshape(
        (num_devices, per_device_batch_size, *batch['targets'].shape[1:]))
    return batch

class TfdsIterableDataset(IterableDataset):
    def __init__(self, tfds_iterator, device):
        super().__init__()
        self.tfds_iterator = tfds_iterator
        self.device = device

    def __iter__(self):
        for image_tensor, target_tensor in self.tfds_iterator:
            yield image_tensor, target_tensor
    
    @staticmethod
    def _to_torch_iterator(tf_dataset):
        for example in tf_dataset.as_numpy_iterator():
            image = example['inputs']
            target = example['targets']

            image_tensor = torch.from_numpy(image).permute(0, 3, 1, 2)
            target_tensor = torch.tensor(target, dtype=torch.long)
 
            yield image_tensor, target_tensor

def _get_imagenet_v2_dataloader(data_dir: str, batch_size: int, num_workers: int) -> Dataloader:
    print(f"Loading ImageNet-V2 dataset using tfds")

    def _preprocess_for_eval(example: dict) -> dict:
        
        image_bytes = example['image']
        label = example['label']
        # Decode and center crop the image
        shape = tf.io.extract_jpeg_shape(image_bytes)
        image_height = shape[0]
        image_width = shape[1]

        padded_center_crop_size = tf.cast(
            (CENTER_CROP_SIZE / RESIZE_SIZE) *
            tf.cast(tf.minimum(image_height, image_width), tf.float32),
            tf.int32)

        offset_height = ((image_height - padded_center_crop_size) + 1) // 2
        offset_width = ((image_width - padded_center_crop_size) + 1) // 2
        crop_window = tf.stack([
            offset_height,
            offset_width,
            padded_center_crop_size,
            padded_center_crop_size
        ])
        
        image = tf.io.decode_and_crop_jpeg(image_bytes, crop_window, channels=3)
        image = tf.image.resize(
            [image], [CENTER_CROP_SIZE, CENTER_CROP_SIZE], method=tf.image.ResizeMethod.BICUBIC)
        image = tf.reshape(image, [CENTER_CROP_SIZE, CENTER_CROP_SIZE, 3])

        # normalize the image
        image -= tf.constant(IMG_MEAN_IMAGENET_V2, shape=[1, 1, 3], dtype=image.dtype)
        image /= tf.constant(IMG_STD_IMAGENET_V2, shape=[1, 1, 3], dtype=image.dtype)
        image = tf.image.convert_image_dtype(image, dtype=tf.float32)

        return {'inputs': image, 'targets': label}
    
    ds = tf.load(
        'imagenetv2/matched-frequency:3.0.0',
        split='test',
        data_dir=data_dir,
        decoders={'image': tfds.decode.SkipDecoding(),
        },
    )
    ds = ds.map(_process_for_eval, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size, drop_reminder = False)
    if batch_size % N_GPUS != 0 and USE_PYTORCH_DDP:
        raise ValueError(f"batch_size ({batch_size}) must be divisible by the number of GPUs ({N_GPUS}) when using PyTorch DDP.")
    
    shared_fn = functools.partial(shared_np, num_devices=N_GPUS)
    it = ds.as_numpy_iterator()
    it = map(shared_fn, it)


    ds = ds.prefetch(tf.data.AUTOTUNE)

    torch_iterator = TfdsIterableDataset._to_torch_iterator(ds)
    pytorch_iterable_dataset = TfdsIterableDataset(torch_iterator)

    dataloader = Dataloader(
        dataset=pytorch_iterable_dataset,
        batch_size = None,
        shuffle = False,
        num_workers = num_workers,
        pin_memory = True
    )
    return dataloader

def load_dataset(
    split: str,
    data_dir: str,
    batch_size: int,
    num_workers: int = 4
) -> Dataloader:
    if split not in ['train', 'validation', 'test']:
        raise ValueError(f"Split '{split}' is not supported. Choose from 'train', 'validation', 'test'.")
    if split == 'test':
        return _get_imagenet_v2_dataloader(data_dir, batch_size, num_workers)
    
    if split == 'train':
        transform_pipeline = transforms.Compose([
            transforms.RandomResizedCrop(CENTER_CROP_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMG_MEAN, std=IMG_STD)
        ])
        folder = 'train'
        shuffle = True
    else: 
        transform_pipeline = transforms.Compose([
            transforms.Resize(RESIZE_SIZE),
            transforms.CenterCrop(CENTER_CROP_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMG_MEAN, std=IMG_STD)
        ])
        folder = 'val'
        shuffle = False
    
    dataset_path = os.path.join(data_dir, 'imagenet2012', folder)
    if not os.path.exists(dataset_path):
         raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. "
            "Please ensure you have downloaded and prepared the ImageNet-1k dataset "
            "or run TFDS download first, which will place it in the specified data_dir."
         )
    dataset = datasets.ImageFolder(root=dataset_path, transform=transform_pipeline)
    dataloader = Dataloader(
        dataset = dataset,
        batch_size = batch_size,
        shuffle = shuffle,
        num_workers = num_workers,
        pin_memory = True,
        drop_last = (split == 'train')
    )
    return dataloader