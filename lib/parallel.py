def str2bool(value):

    import argparse

    if isinstance(value, bool):
        return value
    if value.lower() in ("y"):
        return True
    elif value.lower() in ("n"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")
