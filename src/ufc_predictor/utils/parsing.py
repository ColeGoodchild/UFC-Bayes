import re
import numpy as np

def parse_height(value):
    if value is None:
        return np.nan
    m = re.search(r"(\d+)'\s*(\d+)", str(value))
    return int(m.group(1))*12 + int(m.group(2)) if m else np.nan

def parse_inches(value):
    if value is None:
        return np.nan
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(value))
    return float(m.group(1)) if m else np.nan
