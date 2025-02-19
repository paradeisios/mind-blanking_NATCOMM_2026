#!/usr/bin/env python3

# author: BOULAKIS Paradeisios Alexandros
# date: 2019-02-19
# email: paradeisios.boulakis@uliege.be
# affiliation: Physiology of Cognition Lab, GIGA CRC Human Imaging

# %%
import argparse


def str2bool(value):
    """
    Converts a string input into a boolean value.

    Interprets common string representations of boolean values, such as:
    - "yes", "true", "t", "y", "1" → True
    - "no", "false", "f", "n", "0" → False
    If the input is already a boolean, it is returned as is.

    Args:
        value (str or bool): The input value to convert.

    Returns:
        bool: The corresponding boolean value.

    Raises:
        argparse.ArgumentTypeError: If the input cannot be interpreted as a boolean.
    """

    if isinstance(value, bool):
        return value
    if value.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif value.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")
