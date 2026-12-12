import inspect
from textwrap import dedent

import numpy as np
import SimpleITK as sitk

from nnunet.inference import segmentation_export
from nnunet.network_architecture import neural_network
from nnunet.preprocessing import preprocessing


_original = preprocessing.resample_data_or_seg


def resample(data, new_shape, is_seg, axis=None, order=3, do_separate_z=False, order_z=0):
    if not do_separate_z or order_z != 0 or np.array_equal(data.shape[1:], new_shape):
        return _original(data, new_shape, is_seg, axis, order, do_separate_z, order_z)
    if len(axis) != 1:
        return _original(data, new_shape, is_seg, axis, order, do_separate_z, order_z)

    separate_axis = int(axis[0])
    old_length = data.shape[separate_axis + 1]
    new_length = new_shape[separate_axis]
    coordinates = (float(old_length) / new_length) * (np.arange(new_length) + 0.5) - 0.5
    source_index = np.clip(np.floor(coordinates + 0.5).astype(np.intp), 0, old_length - 1)
    plane_shape = tuple(value for i, value in enumerate(new_shape) if i != separate_axis)
    result = np.empty((data.shape[0], *new_shape), dtype=data.dtype)

    for source, dest in zip(data, result):
        source_planes = np.moveaxis(source, separate_axis, 0)
        dest_planes = np.moveaxis(dest, separate_axis, 0)
        for i, plane in enumerate(source_planes):
            targets = np.flatnonzero(source_index == i)
            if not len(targets):
                continue
            plane = plane.astype(float)
            if is_seg:
                resized = preprocessing.resize_segmentation(plane, plane_shape, order)
            else:
                resized = preprocessing.resize(plane, plane_shape, order, mode="edge", anti_aliasing=False)
            dest_planes[targets] = resized.astype(data.dtype)
    return result


def install():
    preprocessing.resample_data_or_seg = resample
    segmentation_export.resample_data_or_seg = resample
    install_tiling_weights()


def install_tiling_weights():
    network = neural_network.SegmentationNetwork
    method = "_internal_predict_3D_3Dconv_tiled"
    original = getattr(network, method)
    if getattr(original, "_bench_weights_installed", False):
        return
    source = dedent(inspect.getsource(original))
    weights = "aggregated_nb_of_predictions = np.zeros([self.num_classes] + list(data.shape[1:]), dtype=np.float32)"
    if source.count(weights) != 1:
        raise ValueError("Unexpected nnU-Net v1 prediction source")
    source = source.replace(weights, weights.replace("[self.num_classes]", "[1]"))
    source = source.replace("    del aggregated_nb_of_predictions\n",
                            "    del aggregated_nb_of_predictions\n"
                            "    if not all_in_gpu and getattr(self, '_bench_probabilities_only', False):\n"
                            "        return None, aggregated_results\n")
    namespace = {}
    exec(compile(source, inspect.getfile(original), "exec"), vars(neural_network), namespace)
    method_function = namespace[method]
    method_function._bench_weights_installed = True
    setattr(network, method, method_function)


def save_classes(probabilities, destination, properties, settings, region_class_order=None):
    shape = properties["size_after_cropping"]
    axis = None
    force = settings.get("force_separate_z")
    candidates = (properties["original_spacing"], properties["spacing_after_resampling"])
    if force is True:
        axis = preprocessing.get_lowres_axis(candidates[0])
    elif force is None:
        for spacing in candidates:
            if preprocessing.get_do_separate_z(spacing):
                axis = preprocessing.get_lowres_axis(spacing)
                break
    group_axes = axis is not None and len(axis) == 1
    labels = np.zeros(shape, dtype=np.uint8)
    best = None
    for index in range(len(probabilities)):
        values = resample(probabilities[index:index + 1], shape, False, axis,
                          settings.get("interpolation_order", 1), group_axes,
                          settings.get("interpolation_order_z", 0))[0]
        if region_class_order is not None:
            labels[values > 0.5] = region_class_order[index]
        elif best is None:
            best = values
        else:
            wins = values > best
            labels[wins] = index
            np.copyto(best, values, where=wins)
            del wins
        del values
    del best
    if properties.get("crop_bbox") is not None:
        full = np.zeros(properties["original_size_of_raw_data"], dtype=np.uint8)
        crop = tuple(slice(int(box[0]), int(box[0]) + size)
                     for box, size in zip(properties["crop_bbox"], labels.shape))
        full[crop] = labels
        labels = full
    image = sitk.GetImageFromArray(labels)
    image.SetOrigin(properties["itk_origin"])
    image.SetSpacing(properties["itk_spacing"])
    image.SetDirection(properties["itk_direction"])
    sitk.WriteImage(image, destination)
