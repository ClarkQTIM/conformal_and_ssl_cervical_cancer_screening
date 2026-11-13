"""
Opening image files, and finding them on disk.

Why this file exists
--------------------
In 2024 an image that could not be read was silently replaced by a black image,
and a file that was cut short was loaded with its missing part filled in (audit
finding T6; fork main_dino.py lines 87 and 100-104). Nobody knows how often that
happened.

The redo has exactly one function that opens an image, `open_image_as_rgb`. It
either returns the fully decoded image or raises an error. The manifest builder
uses it to test every image before training, and the training dataset uses the
same function, so "readable" means the same thing in both places.
"""

import os

import numpy
from PIL import Image, ImageFile


def open_image_as_rgb(image_path):
    """Open an image file, decode all of it, and return it as an RGB image.

    Raises an error if the file is missing, damaged or cut short. There is no
    fallback of any kind.

    The check on `LOAD_TRUNCATED_IMAGES` is there because that switch is global:
    any imported library could turn it on, and cut-short files would then load
    without complaint, as they did in 2024.
    """
    if ImageFile.LOAD_TRUNCATED_IMAGES:
        raise RuntimeError("PIL's LOAD_TRUNCATED_IMAGES is switched on; cut-short images would load silently")

    with Image.open(image_path) as image:
        rgb_image = image.convert("RGB")  # convert() decodes the whole file
    return rgb_image


def inspect_one_image(image_path):
    """Try to open one image and describe it, or say why it cannot be opened.

    Why: the manifest builder opens every image once before training (handoff 6.1,
    step 4). While the image is open it also notes a few facts that cost nothing
    extra: its size, its colour mode, and its darkest and brightest value (which
    tell whether the intensity step will change it).

    Returns a dictionary. 'readable' is True or False, and 'image_path' repeats the
    path so that the caller can match results to images by path. No exception
    escapes: the purpose here is to list every image that fails, whatever the
    reason, so any error is caught and returned with its type and message.
    Nothing is hidden; the caller counts and lists each failure.
    """
    try:
        rgb_image = open_image_as_rgb(image_path)
        with Image.open(image_path) as image_header:
            mode_in_file = image_header.mode
    except Exception as error:
        return {
            "image_path": image_path,
            "readable": False,
            "error_type": type(error).__name__,
            "error_message": str(error),
        }

    pixel_values = numpy.asarray(rgb_image)
    return {
        "image_path": image_path,
        "readable": True,
        "width": rgb_image.width,
        "height": rgb_image.height,
        "mode_in_file": mode_in_file,
        "darkest_value": int(pixel_values.min()),
        "brightest_value": int(pixel_values.max()),
    }


def index_files_by_name(top_folder):
    """Walk a folder and its subfolders; return a dictionary: file name -> list of full paths.

    Why: the 2024 pool list holds paths on the old machine. The images now live
    under one master folder, possibly in subfolders, so each one has to be found
    again by its file name (handoff 6.1, step 1). A name can turn up more than
    once; the list keeps every place, sorted, so the caller can report that.
    """
    paths_of_file_name = {}
    for folder, _subfolders, file_names in os.walk(top_folder):
        for file_name in file_names:
            paths_of_file_name.setdefault(file_name, []).append(os.path.join(folder, file_name))

    for file_name in paths_of_file_name:
        paths_of_file_name[file_name].sort()
    return paths_of_file_name
