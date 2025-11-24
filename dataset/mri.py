# MRI paired dataset for I2SB contrast transfer.
# Loads complex MRI data from HDF5 files. A->B direction (A=source, B=target).
# Supports real/imag (2ch) or magnitude (1ch) representation.

import os
import time
import warnings
from typing import List, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

SliceIndex = Tuple[str, str]


class MriDataset(Dataset):
    """Paired MRI dataset for I2SB. Returns (source, target, label)."""

    def __init__(self, opt, log, train=True):
        super().__init__()
        self.opt = opt
        self.log = log
        self.train = train

        self.slice_prefix = getattr(opt, 'mri_slice_prefix', 'slices_')
        self.representation = getattr(opt, 'mri_representation', 'magnitude')
        self.normalize_method = getattr(opt, 'mri_normalize_method', 'per_slice')
        self.image_size = opt.image_size

        # Directory setup
        phase = 'train' if train else 'val'
        self.dir_A = os.path.join(opt.dataset_dir, f'{phase}A')
        self.dir_B = os.path.join(opt.dataset_dir, f'{phase}B')

        if not os.path.exists(self.dir_A) and not train:
            self.dir_A = os.path.join(opt.dataset_dir, 'testA')
            self.dir_B = os.path.join(opt.dataset_dir, 'testB')

        # Index slices
        self.A_indices = self._index_directory(self.dir_A)
        self.B_indices = self._index_directory(self.dir_B)

        if len(self.A_indices) == 0:
            raise RuntimeError(f'No MRI slices found under {self.dir_A}')
        if len(self.B_indices) == 0:
            raise RuntimeError(f'No MRI slices found under {self.dir_B}')

        # Build paired indices
        self._build_paired_indices()

        # Compute per-case normalization if needed
        self.norm_constants_A = {}
        self.norm_constants_B = {}
        if self.normalize_method == 'per_case':
            log.info('Computing per-case normalization constants...')
            self.norm_constants_A = self._compute_norm_constants(self.A_indices)
            self.norm_constants_B = self._compute_norm_constants(self.B_indices)

        log.info(f'[MRI Dataset] {phase}: {len(self)} paired slices, '
                 f'repr={self.representation}, norm={self.normalize_method}')

    def _safe_open_h5(self, path, mode='r', max_retries=10, wait_time=5):
        for attempt in range(max_retries):
            try:
                return h5py.File(path, mode)
            except (OSError, IOError, BlockingIOError) as e:
                if attempt < max_retries - 1:
                    time.sleep(wait_time)
                else:
                    raise
        return None

    def _index_directory(self, directory: str) -> List[SliceIndex]:
        if not os.path.isdir(directory):
            raise RuntimeError(f'Directory {directory} not found')
        indices = []
        for root, _, files in os.walk(directory):
            for fname in sorted(files):
                if not fname.lower().endswith(('.h5', '.hdf5')):
                    continue
                path = os.path.join(root, fname)
                indices.extend(self._list_slices(path))
        indices.sort()
        return indices

    def _list_slices(self, h5_path: str) -> List[SliceIndex]:
        slices = []
        try:
            with self._safe_open_h5(h5_path, 'r') as f:
                keys = [k for k in sorted(f.keys())
                        if k.startswith(self.slice_prefix)
                        and f[k].ndim == 3 and f[k].shape[-1] >= 1]
                # Exclude first/last 5 slices if enough slices
                if len(keys) > 10:
                    keys = keys[5:-5]
                for k in keys:
                    slices.append((h5_path, k))
        except Exception as e:
            warnings.warn(f'Skipping {h5_path}: {e}')
        return slices

    def _build_paired_indices(self):
        """Match A and B slices by case name and slice index."""
        def build_lookup(indices, root):
            lookup = {}
            for path, key in indices:
                rel = os.path.relpath(path, root)
                case = os.path.splitext(os.path.basename(rel))[0].lower()
                # Remove domain suffixes
                for suffix in ('_a', '_b', '-a', '-b'):
                    if case.endswith(suffix):
                        case = case[:-len(suffix)]
                        break
                # Extract slice number
                slice_num = key.replace(self.slice_prefix, '').lstrip('0') or '0'
                pair_key = f'{case}::{slice_num}'
                if pair_key not in lookup:
                    lookup[pair_key] = (path, key)
            return lookup

        a_lookup = build_lookup(self.A_indices, self.dir_A)
        b_lookup = build_lookup(self.B_indices, self.dir_B)

        shared = sorted(set(a_lookup.keys()) & set(b_lookup.keys()))
        if not shared:
            raise RuntimeError('No matching slices between A and B domains')

        self._paired_keys = shared
        self._a_lookup = a_lookup
        self._b_lookup = b_lookup

    def _compute_norm_constants(self, indices: List[SliceIndex]) -> dict:
        case_slices = {}
        for path, key in indices:
            if path not in case_slices:
                case_slices[path] = []
            case_slices[path].append(key)

        constants = {}
        for path, keys in case_slices.items():
            mags = []
            try:
                with self._safe_open_h5(path, 'r') as f:
                    for k in keys:
                        data = f[k][...]
                        if data.shape[-1] >= 2:
                            mag = np.sqrt(data[..., 0]**2 + data[..., 1]**2)
                        else:
                            mag = np.abs(data[..., 0])
                        mags.append(mag.flatten())
                all_mags = np.concatenate(mags)
                constants[path] = np.median(all_mags)
                if constants[path] < 1e-8:
                    constants[path] = 1.0
            except Exception:
                constants[path] = 1.0
        return constants

    def __len__(self):
        return len(self._paired_keys)

    def __getitem__(self, index):
        key = self._paired_keys[index % len(self._paired_keys)]
        a_path, a_key = self._a_lookup[key]
        b_path, b_key = self._b_lookup[key]

        # Load and process: A=source(x1), B=target(x0)
        source = self._load_slice(a_path, a_key, self.norm_constants_A)
        target = self._load_slice(b_path, b_key, self.norm_constants_B)

        # Center crop to image_size
        source = self._center_crop(source, self.image_size)
        target = self._center_crop(target, self.image_size)

        # I2SB expects (clean/target, corrupt/source, label) for mixture mode
        # But we return (source, target, label) and handle in sample_batch
        dummy_label = 0
        return target, source, dummy_label

    def _load_slice(self, path: str, key: str, norm_constants: dict) -> torch.Tensor:
        with self._safe_open_h5(path, 'r') as f:
            data = f[key][...]

        if data.ndim != 3:
            raise ValueError(f'Expected 3D data, got {data.ndim}D')

        if self.representation == 'real_imag':
            if data.shape[-1] < 2:
                raise ValueError(f'Need 2 channels for real_imag, got {data.shape[-1]}')
            tensor = torch.from_numpy(
                np.ascontiguousarray(np.transpose(data[..., :2], (2, 0, 1)))
            ).float()
        else:  # magnitude
            if data.shape[-1] >= 2:
                mag = np.sqrt(data[..., 0]**2 + data[..., 1]**2)
            else:
                mag = np.abs(data[..., 0])
            tensor = torch.from_numpy(
                np.ascontiguousarray(mag[None, ...])
            ).float()

        # Normalization
        if self.normalize_method == 'per_slice':
            t_max = tensor.abs().max()
            if t_max > 0:
                tensor = tensor / t_max
            tensor = tensor * 2 - 1  # [0,1] -> [-1,1]

        elif self.normalize_method == 'per_case':
            if path in norm_constants:
                tensor = tensor / norm_constants[path]
            tensor = torch.clamp(tensor, 0, 1)
            tensor = tensor * 2 - 1

        elif self.normalize_method == 'percentile_95':
            t_max = tensor.abs().max()
            if t_max > 0:
                tensor = tensor / t_max
            tensor = tensor * 2 - 1

        else:  # none - just scale to roughly [-1, 1]
            t_max = tensor.abs().max()
            if t_max > 0:
                tensor = tensor / t_max
            tensor = tensor * 2 - 1

        return tensor

    def _center_crop(self, tensor: torch.Tensor, size: int) -> torch.Tensor:
        _, h, w = tensor.shape
        if h < size or w < size:
            raise ValueError(f'Cannot crop {tensor.shape} to {size}x{size}')
        top = (h - size) // 2
        left = (w - size) // 2
        return tensor[:, top:top+size, left:left+size]


def build_mri_dataset(opt, log, train=True):
    """Build MRI dataset for I2SB."""
    return MriDataset(opt, log, train=train)
