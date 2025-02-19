#!/usr/bin/env python3

# author: BOULAKIS Paradeisios Alexandros
# date: 2019-02-19
# email: paradeisios.boulakis@uliege.be
# affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging
# %%
import sys
import logging

from mne.utils import logger
from mne.utils._logging import WrapStdOut


# %%
def get_versions(sys):
    """
    Retrieves the versions of Python and imported modules.

    Args:
        sys (module): The sys module.

    Returns:
        dict: A dictionary with module names as keys and their versions as values.
              Includes "python" for the Python version.
    """

    module_versions = {}
    module_versions["python"] = sys.version
    for name, module in sys.modules.copy().items():
        if "." in name or "_curses" in name:
            continue
        module_versions[name] = getattr(module, "__version__", None)
    return module_versions


def log_versions():
    """
    Logs the versions of Python and a predefined list of common scientific libraries.

    The function retrieves the versions of Python and a set of specified libraries
    (numpy, scipy, pandas, nipype, nilearn, sklearn, emd) using the `get_versions` function.
    It then logs the version information using the logger.

    Logs:
        - Python version
        - Library versions for numpy, scipy, pandas, nipype, nilearn, sklearn, emd (if available).
    """

    default_pkgs = ["numpy", "scipy", "pandas", "nipype", "nilearn", "sklearn", "emd"]

    versions = get_versions(sys)
    logger.info("===== Lib Versions =====")
    logger.info(f"Python: {versions['python']}")
    for pkg in default_pkgs:
        if pkg in versions:
            logger.info(f"{pkg}: {versions[pkg]}")
    logger.info("========================")


def configure_logging(project):
    """
    Configures logging to output messages to both a file and stdout.

    This function modifies the logging configuration by:
    1. Iterating through existing log handlers and removing any handlers that are not `FileHandler`.
    2. Setting the log message format for `FileHandler` to include the date, log level, project name, and message.
    3. Adding a `StreamHandler` to log messages to stdout with the same format as file logging.

    The log format is set to: "DATE - PROJECT - LEVEL - MESSAGE" with the date formatted as "DD/MM/YYYY HH:MM:SS".

    Args:
        project (str): The name of the project to be included in the log format (replaces "MONASH").
    """
    handlers = logger.handlers
    output_format = "%(asctime)s - " + project + " - %(levelname)s - %(message)s"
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
    """
    Closes and removes all file-based logging handlers from the logger.

    This function iterates through all logging handlers and removes any handlers
    that are instances of `logging.FileHandler`, ensuring that file logging is stopped.
    """
    handlers = logger.handlers
    for h in handlers:
        if isinstance(h, logging.FileHandler):
            h.close()
            logger.removeHandler(h)


# %%
