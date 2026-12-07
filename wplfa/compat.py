"""Compatibility shims for pylidc 0.2.3 on Python 3.12 and NumPy >= 1.24.

pylidc uses np.int/np.float/np.bool (removed in NumPy 1.24) and
configparser.SafeConfigParser (removed in Python 3.12). Call `import_pylidc`
instead of `import pylidc` everywhere.
"""
import configparser
import os
import warnings


def _patch():
    import numpy as np
    for name, typ in (("int", int), ("float", float), ("bool", bool),
                      ("object", object), ("str", str)):
        if name not in np.__dict__:
            setattr(np, name, typ)
    if not hasattr(configparser, "SafeConfigParser"):
        configparser.SafeConfigParser = configparser.ConfigParser


def write_pylidc_config(dicom_root):
    """pylidc reads the DICOM root from ~/.pylidcrc."""
    path = os.path.join(os.path.expanduser("~"), ".pylidcrc")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(f"[dicom]\npath = {dicom_root}\nwarn = True\n")
    return path


def import_pylidc(dicom_root=None):
    _patch()
    if dicom_root is not None:
        write_pylidc_config(dicom_root)
    warnings.filterwarnings("ignore", module="pylidc")
    import pylidc
    from pylidc.utils import consensus
    return pylidc, consensus
