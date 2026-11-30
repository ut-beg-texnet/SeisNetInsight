"""Google Earth raster overlays shared by the app and headless CLI."""

from __future__ import annotations

import io
import zipfile
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
from cmcrameri import cm as cmc
from matplotlib.colors import Normalize
from PIL import Image

from .config import GridParameters
from .maps import PRIORITY_COLORS, PRIORITY_LEVELS

OVERLAY_ALPHA = 0.7


def _rgba_overlay_png(rgba: np.ndarray) -> bytes:
    # Grid rows are ordered south to north. PNG rows start at the north edge.
    pixels = np.clip(rgba[::-1] * 255.0, 0, 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def _ground_overlay_kmz(rgba: np.ndarray, name: str, params: GridParameters) -> bytes:
    name = escape(name)
    south, north = params.lats
    west, east = params.lons
    kml = f"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>{name}</name>
    <GroundOverlay>
      <name>{name}</name>
      <Icon><href>overlay.png</href></Icon>
      <LatLonBox>
        <north>{north:.6f}</north>
        <south>{south:.6f}</south>
        <east>{east:.6f}</east>
        <west>{west:.6f}</west>
      </LatLonBox>
    </GroundOverlay>
  </Document>
</kml>
"""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for filename, content in (("doc.kml", kml), ("overlay.png", _rgba_overlay_png(rgba))):
            # Omit creation times so repeated exports of the same grid agree.
            archive.writestr(zipfile.ZipInfo(filename), content, compress_type=zipfile.ZIP_DEFLATED)
    return buffer.getvalue()


def feature_overlay_kmz(df: pd.DataFrame, feature: str, params: GridParameters) -> bytes | None:
    if feature not in df.columns:
        return None
    values = df.pivot_table(index="latitude", columns="longitude", values=feature, aggfunc="mean").to_numpy()
    valid = np.isfinite(values)
    if not valid.any():
        return None
    lower, upper = 0.0, 1.0
    if feature != "composite_index":
        minimum, maximum = values[valid].min(), values[valid].max()
        if maximum > minimum:
            lower, upper = minimum, maximum
    rgba = cmc.batlowW_r(Normalize(vmin=lower, vmax=upper)(values))
    rgba[..., 3] = np.where(valid, OVERLAY_ALPHA, 0.0)
    return _ground_overlay_kmz(rgba, feature, params)


def priority_overlay_kmz(df: pd.DataFrame, params: GridParameters) -> bytes | None:
    if "priority_label" not in df.columns:
        return None
    labels = df.pivot_table(
        index="latitude", columns="longitude", values="priority_label", aggfunc="first",
    ).to_numpy(dtype=object)
    if not labels.size:
        return None
    rgba = np.zeros(labels.shape + (4,), dtype=float)
    for label in pd.unique(labels.ravel()):
        if pd.isna(label):
            continue
        rgb = PRIORITY_COLORS.get(label, PRIORITY_COLORS[PRIORITY_LEVELS[-1]])
        rgba[labels == label] = [*(np.asarray(rgb) / 255.0), OVERLAY_ALPHA]
    return _ground_overlay_kmz(rgba, "priority_overlay", params)
