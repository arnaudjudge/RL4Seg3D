from pathlib import Path

import torch
import numpy as np
import nibabel as nib
import argparse

from tqdm import tqdm

# View strings the FiLM-conditioned models accept. A model exported before view
# conditioning takes no view at all; both are handled, see call_model().
KNOWN_VIEWS = ("a2c", "a3c", "a4c")


# DICOM PhysicalUnitsXDirection: 3 means centimetres, the only unit these probes report.
_DICOM_UNITS_CM = 3


def load_input(path):
    """Read a NIfTI or DICOM sequence as ``(image (X, Y, T) float32, spacing, affine)``.

    Both formats reach the model on the same footing, so nothing downstream needs to know
    which it was. Spacing is in millimetres either way.
    """
    path = Path(path)
    if path.suffix.lower() == ".dcm" or "".join(path.suffixes[-2:]).lower() not in (
            ".nii", ".nii.gz") and path.suffix.lower() != ".nii":
        return _load_dicom(path)
    nii = nib.load(path)
    return nii.get_fdata().astype(np.float32), nii.header.get_zooms()[:3], nii.affine


def _load_dicom(path):
    """Ultrasound DICOM -> the same (X, Y, T) layout a NIfTI of this dataset has.

    Three things these files make necessary, all observed rather than assumed:

    * frames are RGB (the probe burns in overlays), so channels are averaged to grey;
    * neither PixelSpacing nor ImagerPixelSpacing is present -- the only calibration is
      ``SequenceOfUltrasoundRegions[0].PhysicalDeltaX/Y``, in CENTIMETRES, hence the x10;
    * ``pixel_array`` is (T, rows, cols), which transposes to (cols, rows, T).

    Falls back to 1mm isotropic if a file carries no calibration at all, which makes the
    resample a no-op rather than a wrong guess -- and says so, loudly.
    """
    import pydicom

    dcm = pydicom.dcmread(str(path))
    arr = dcm.pixel_array
    if arr.ndim > 3:
        arr = arr.mean(-1)

    spacing = None
    if "PixelSpacing" in dcm:
        # DICOM orders this [row spacing, column spacing]; the array is transposed to
        # (cols, rows, T) below, so column spacing has to come first.
        row, col = (float(v) for v in dcm.PixelSpacing)
        spacing = [col, row, 1.0]
    elif "ImagerPixelSpacing" in dcm:
        row, col = (float(v) for v in dcm.ImagerPixelSpacing)
        spacing = [col, row, 1.0]
    elif "SequenceOfUltrasoundRegions" in dcm:
        region = dcm.SequenceOfUltrasoundRegions[0]
        dx, dy = getattr(region, "PhysicalDeltaX", None), getattr(region, "PhysicalDeltaY", None)
        if dx is not None and dy is not None:
            units = getattr(region, "PhysicalUnitsXDirection", _DICOM_UNITS_CM)
            if units != _DICOM_UNITS_CM:
                raise ValueError(
                    f"{path.name}: ultrasound region spacing is in units code {units}, not "
                    f"centimetres ({_DICOM_UNITS_CM}); the conversion below would be wrong."
                )
            spacing = [abs(float(dx)) * 10, abs(float(dy)) * 10, 1.0]
    if spacing is None:
        print(f"WARNING: {path.name} carries no pixel calibration; assuming 1mm isotropic, "
              f"which will segment at the wrong scale.")
        spacing = [1.0, 1.0, 1.0]

    image = arr.transpose((2, 1, 0)).astype(np.float32)  # (T, rows, cols) -> (cols, rows, T)
    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
    return image, tuple(spacing), affine


def find_view(path):
    """Pick the view out of a case's path, the way the rest of the project does.

    icardio-style trees put it in a directory (``.../st-X/a4c/di-Y.nii.gz``); failing that
    the filename is checked. Returns None when nothing matches, which is a hard error for a
    conditioned model -- guessing a view would silently segment the case as the wrong
    chamber rather than fail.
    """
    path = Path(path)
    for part in reversed(path.parts[:-1]):
        if part.lower() in KNOWN_VIEWS:
            return part.lower()
    name = path.name.lower()
    for view in KNOWN_VIEWS:
        if view in name:
            return view
    return None


def resize_in_plane(img, new_H, new_W, order):
    """Resize the in-plane axes of an (H, W, T) volume, frame by frame.

    ``order='linear'`` for intensities and reward maps, ``'nearest'`` for label maps (a
    linear interpolation between labels 0 and 2 would invent a label 1 boundary that the
    model never predicted).
    """
    tensor = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[:, None]
    mode = "bilinear" if order == "linear" else "nearest"
    kwargs = {"align_corners": False} if mode == "bilinear" else {}
    out = torch.nn.functional.interpolate(
        tensor.float(), size=(new_H, new_W), mode=mode, **kwargs
    )
    return out[:, 0].permute(1, 2, 0).numpy()


def equalize(img):
    """Per-frame CLAHE, the contrast normalisation the training images were built with.

    The models are trained on the ``maple_norm`` dataset, which is
    ``equalize_adapthist(frame, clip_limit=0.01)`` applied frame by frame
    (rl4seg3d/scripts/normalise_images.py). Images that have not been through it are out of
    distribution, so this belongs on any raw input -- but applying it twice is just as wrong,
    which is why it is a flag rather than the default.
    """
    import skimage.exposure as exp
    out = np.empty_like(img)
    for i in range(img.shape[-1]):
        out[..., i] = exp.equalize_adapthist(img[..., i], clip_limit=0.01)
    return out


def adjust_image(img, spacing, equalize_hist=False):
    """
    Normalize image and rescale to target spacing (0.37 mm in-plane).
    """
    img = np.asarray(img, dtype=np.float32)
    img = img / (img.max() if img.max() > 0 else 1.0)  # normalize safely
    if equalize_hist:
        # Before the resample, matching the order in predict_3d.py's dataset.
        img = equalize(img).astype(np.float32)

    H, W, T = img.shape

    # --- Rescale in-plane spacing to 0.37 mm ---
    target_spacing = (0.37, 0.37)
    scale_h = spacing[0] / target_spacing[0]
    scale_w = spacing[1] / target_spacing[1]
    new_H = int(round(H * scale_h))
    new_W = int(round(W * scale_w))

    # Every case is resampled, as predict_3d.py's tio.Resample is. Bilinear: the model was
    # trained and validated on torchio's linearly resampled volumes.
    if (new_H, new_W) != (H, W):
        print(f"Rescaling from spacing {spacing[:2]} -> {target_spacing} "
              f"({H}x{W} -> {new_H}x{new_W})")
        img = resize_in_plane(img, new_H, new_W, "linear")

    return img, spacing, (H, W, T)


def restore_image(processed_img, original_shape, order="linear"):
    """
    Undo the spacing adjustment, putting an output back on the input's own grid.

    Driven by the shape the model actually produced rather than by recomputing the spacing
    test: whatever adjust_image did or skipped, resizing exactly when the in-plane shape
    differs is self-consistent, and the two can no longer disagree about whether a resample
    happened.

    processed_img: np.ndarray of shape (H', W', T')
    original_shape: tuple from original_nii.shape
    order: 'nearest' for label maps, 'linear' for images and reward maps
    """
    H0, W0, _ = original_shape
    if processed_img.shape[:2] == (H0, W0):
        return processed_img
    return resize_in_plane(processed_img, H0, W0, order)


def resolve_device(requested=None):
    """Pick the device to run on: what was asked for, else the best available.

    Auto-detection is cuda then cpu. Any device may still be named explicitly, and an
    explicit choice is honoured as given rather than silently downgraded, so a machine that
    was meant to use its GPU fails loudly instead of quietly taking 25x longer on the CPU.
    """
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# Label colours, matching the overlays the rest of the project draws
# (gif_compare_prev_model.py, eval_from_nifti_3D.py): LV green, myocardium red.
_LABEL_COLOURS = {1: (0, 255, 0), 2: (255, 0, 0)}
_OVERLAY_ALPHA = 0.35


def save_overlay_gif(image, seg, path, duration_ms=100):
    """Write an animated overlay of ``seg`` on ``image``, both (X, Y, T) on the same grid.

    Frames are transposed for display, as every figure in this project is, so the result is
    oriented the way the gifs from gif_compare_prev_model.py are.

    Pillow rather than matplotlib: it is the lighter dependency of the two and writes GIFs
    directly, and either way this is imported only when --gif is passed, so the script still
    runs in an environment that has neither.
    """
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover - depends on the caller's environment
        raise SystemExit("--gif needs Pillow installed (pip install pillow)")

    img = np.asarray(image, dtype=np.float32)
    lo, hi = float(img.min()), float(img.max())
    grey = (img - lo) / (hi - lo) if hi > lo else np.zeros_like(img)
    grey = (grey * 255).astype(np.uint8)

    frames = []
    for t in range(img.shape[2]):
        rgb = np.repeat(grey[..., t].T[..., None], 3, axis=-1).astype(np.float32)
        mask = seg[..., t].T
        for label, colour in _LABEL_COLOURS.items():
            selected = mask == label
            if selected.any():
                rgb[selected] = ((1 - _OVERLAY_ALPHA) * rgb[selected]
                                 + _OVERLAY_ALPHA * np.array(colour, dtype=np.float32))
        frames.append(Image.fromarray(rgb.astype(np.uint8)))

    frames[0].save(path, save_all=True, append_images=frames[1:],
                   duration=duration_ms, loop=0, optimize=True)
    print(f"Saved gif: {path}")


def call_model(model, img_tensor, view, tta):
    """Run the model, whether or not it takes a view.

    Models exported before view conditioning have the signature ``(image, tta)``; the FiLM
    ones take ``(image, view, tta)``. Which it is has already been settled by whether the
    model exposes view_names(), and view is None exactly when it does not.

    Deliberately no try/except around the conditioned call: catching RuntimeError to detect
    an unconditioned model also catches every failure raised from inside the model, and then
    reports it as "this model takes no view argument" while re-running and failing a second
    time on the signature. The real error is what should surface.
    """
    if view is None:
        return model(img_tensor, tta)
    return model(img_tensor, view, tta)


def reward_names(model, count):
    """Names for the reward maps, from the model when it carries them."""
    if hasattr(model, "reward_map_names"):
        names = list(model.reward_map_names())
        if len(names) == count:
            return names
    # Older packages carry no names; fall back to the historical order.
    return (["anat", "LM", "apex"] + [f"reward_{i}" for i in range(count)])[:count]


def process_single_file(input_path, output_dir, model, tta=True, view=None,
                        equalize_hist=False, device="cuda", gif=False):
    raw, spacing, affine = load_input(input_path)
    img, original_spacing, original_shape = adjust_image(raw, spacing,
                                                         equalize_hist=equalize_hist)

    H, W, T = img.shape
    if T > min(H, W):
        print(f"Warning: {input_path} — Temporal dimension might not be last.")

    img_tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).to(device)  # (1, 1, H, W, T)
    with torch.no_grad():
        out = call_model(model, img_tensor, view, tta)

    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    in_name = Path(input_path).name.split('.')[0]  # handles .nii, .nii.gz and .dcm

    def save(array, suffix, order):
        restored = restore_image(array, original_shape, order=order)
        if order == "nearest":
            restored = restored.astype(np.uint8)
        nib.save(nib.Nifti1Image(restored, affine=affine),
                 output_dir / f"{in_name}_{suffix}.nii.gz")
        return restored

    # A segmentation-only package returns the mask alone; the full one returns
    # (mask, fused reward, per-net rewards). Both are accepted so the same command works
    # whichever file was passed to --ckpt.
    if isinstance(out, torch.Tensor):
        seg, fused, per_net = out, None, None
    else:
        seg, fused, per_net = out[0], out[1], out[2]

    # Nearest for the label map, linear for the reward maps: resampling labels linearly
    # would fabricate boundary classes.
    restored_seg = save(seg.cpu().numpy(), "segmentation", "nearest")

    if gif:
        # `raw` is the untouched input, so the overlay is drawn on the image as it arrived
        # rather than on the normalised, resampled copy the model saw.
        save_overlay_gif(raw, restored_seg, output_dir / f"{in_name}.gif")

    if per_net is not None:
        save(fused.cpu().numpy(), "reward_fusion", "linear")
        # per_net is (N, H, W, T), one map per reward net, in reward_map_names() order.
        per_net = per_net.cpu().numpy()
        for name, reward_map in zip(reward_names(model, len(per_net)), per_net):
            save(reward_map, f"reward_{name}", "linear")

    print(f"Done processing: {input_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Run lightweight TorchScript RL4Seg model on a NIfTI or DICOM sequence")
    parser.add_argument("--input", "-i", required=True,
                        help="Path to an input NIfTI or DICOM sequence, or a folder of them")
    parser.add_argument("--output", "-o", required=True, help="Path to save output NIfTI files")
    parser.add_argument("--ckpt", "-c", default='./data/checkpoints/rl4seg3d_torchscript_TTA.pt',
                        help="Path to TorchScript checkpoint. Default is ./data/checkpoints/rl4seg3d_torchscript_TTA.pt")
    parser.add_argument("--no_tta", "-t", action="store_false",
                        help="Turn off TTA (faster inference, but reduced segmentation quality)")
    parser.add_argument("--view", "-v", default=None, choices=KNOWN_VIEWS,
                        help="Echo view for the FiLM view conditioning. Detected from each "
                             "file's path when omitted; required by view-conditioned models.")
    parser.add_argument("--equalize", "-e", action="store_true",
                        help="Apply per-frame CLAHE (equalize_adapthist, clip_limit=0.01) "
                             "before inference. The training images were normalised this way, "
                             "so raw images need it -- but images from an already-normalised "
                             "dataset must NOT be equalized twice.")
    parser.add_argument("--gif", "-g", action="store_true",
                        help="Also write <case>.gif: the input sequence with the "
                             "segmentation overlaid. Needs Pillow.")
    parser.add_argument("--device", "-d", default=None,
                        help="Device to run on (cuda, cuda:1, mps, cpu). Defaults to cuda "
                             "when one is visible, else cpu. NOTE: TTA is 25 full "
                             "inference passes, so it is impractically slow on cpu -- pair "
                             "--device cpu with --no_tta.")
    args = parser.parse_args()

    device = resolve_device(args.device)
    print(f"Running on {device}")
    model = torch.jit.load(args.ckpt, map_location=device)
    model.eval()

    conditioned = hasattr(model, "view_names")
    if conditioned:
        print(f"View-conditioned model; accepted views: {list(model.view_names())}")

    def view_for(path):
        """--view wins; otherwise read it off the path, and refuse to guess."""
        if args.view:
            return args.view
        if not conditioned:
            return None
        view = find_view(path)
        if view is None:
            extra = ""
            if Path(path).suffix.lower() == ".dcm":
                # Checked against a real study: these files carry no view anywhere -- not in
                # SeriesDescription, ProtocolName, ViewPosition, nor any other string tag.
                extra = (" DICOM files from this source carry no view tag at all, so --view "
                         "is the only way to supply it.")
            raise ValueError(
                f"No view (one of {KNOWN_VIEWS}) found in the path of {path}, and this model "
                f"is view-conditioned. Pass --view explicitly.{extra}"
            )
        return view

    input_path = Path(args.input)
    if input_path.is_dir():
        nii_files = sorted(list(input_path.rglob("*.nii")) + list(input_path.rglob("*.nii.gz"))
                           + list(input_path.rglob("*.dcm")))
        if not nii_files:
            print(f"No NIfTI or DICOM files found recursively in {input_path}")
            return
        print(f"Found {len(nii_files)} file(s) in {input_path}"
              f"\nProcessing WITH{'OUT' if not args.no_tta else ''} Test-time augmentation (TTA)")
        for file in tqdm(nii_files, desc="Processing files", ncols=80):
            try:
                # beware of negation logic for no_tta arg
                process_single_file(file, args.output, model, args.no_tta, view_for(file),
                                    args.equalize, device, args.gif)
            except Exception as e:
                print(f"Failed on {file}: {e}")
    else:
        print(f"Processing WITH{'OUT' if not args.no_tta else ''} Test-time augmentation (TTA)")
        process_single_file(args.input, args.output, model, args.no_tta,
                            view_for(args.input), args.equalize, device, args.gif)

    print(f"\nOutputs saved to {args.output}")

if __name__ == "__main__":
    main()
