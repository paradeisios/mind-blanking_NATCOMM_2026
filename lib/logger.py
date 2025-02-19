#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 16 17:45:31 2022

@author: paradeisios
"""
# %%
import sys
import logging

from mne.utils import logger
from mne.utils._logging import WrapStdOut


# %%
def get_versions(sys):

    module_versions = {}
    module_versions["python"] = sys.version
    for name, module in sys.modules.copy().items():
        if "." in name or "_curses" in name:
            continue
        module_versions[name] = getattr(module, "__version__", None)
    return module_versions


def log_versions():

    default_pkgs = ["numpy", "scipy", "pandas", "nipype", "nilearn", "sklearn", "emd"]

    versions = get_versions(sys)
    logger.info("===== Lib Versions =====")
    logger.info(f"Python: {versions['python']}")
    for pkg in default_pkgs:
        if pkg in versions:
            logger.info(f"{pkg}: {versions[pkg]}")
    logger.info("========================")


def configure_logging():
    """Set format to file logging and add stdout logging
    Log file messages will be: DATE - LEVEL - MESSAGE
    """
    handlers = logger.handlers
    output_format = "%(asctime)s - MONASH - %(levelname)s - %(message)s"
    date_format = "%d/%m/%Y %H:%M:%S"
    for h in handlers:
        if not isinstance(h, logging.FileHandler):
            logger.removeHandler(h)
            print(f"Removing handler {h}")
        else:
            h.setFormatter(logging.Formatter(output_format, datefmt=date_format))
    lh = logging.StreamHandler(WrapStdOut())
    lh.setFormatter(logging.Formatter(output_format))
    logger.addHandler(lh)


def remove_file_logging():
    """Close and remove logging to file"""
    handlers = logger.handlers
    for h in handlers:
        if isinstance(h, logging.FileHandler):
            h.close()
            logger.removeHandler(h)


# %%
