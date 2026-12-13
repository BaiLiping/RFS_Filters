"""Planar polar and 3D spherical observation geometry in metres and radians."""

import numpy as np

from ..model import Model


def wrap(angle):
    """Signed shortest angular displacement."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def innovation(observed, expected):
    """Only azimuth is periodic. Elevation is measured above horizontal."""
    delta = np.subtract(observed, expected, dtype=float)
    delta[..., 1] = wrap(delta[..., 1])
    return delta


def spherical(displacement):
    """Return range, bearing, optional elevation and the Cartesian Jacobian.

    Leading dimensions are batched. The mask is false on the vertical axis
    (including the origin), where there is no well-defined azimuth.
    """
    delta = np.asarray(displacement, dtype=float)
    if not delta.ndim or delta.shape[-1] not in (2, 3):
        raise ValueError("Expected 2D or 3D displacements")
    x, y = delta[..., 0], delta[..., 1]
    horizontal = np.hypot(x, y)
    valid = horizontal > 1e-10
    h = np.where(valid, horizontal, 1.0)
    distance = np.linalg.norm(delta, axis=-1)
    radial = delta / np.where(valid, distance, 1.0)[..., None]
    bearing = np.arctan2(y, x)
    azimuth = np.zeros_like(delta)
    azimuth[..., 0] = -y / h**2
    azimuth[..., 1] = x / h**2
    if delta.shape[-1] == 2:
        value = np.stack((distance, bearing), axis=-1)
        jacobian = np.stack((radial, azimuth), axis=-2)
    else:
        z = delta[..., 2]
        value = np.stack((distance, bearing, np.arctan2(z, horizontal)), axis=-1)
        elevation = np.stack((-x * z / h, -y * z / h, h), axis=-1)
        elevation /= (h**2 + z**2)[..., None]
        jacobian = np.stack((radial, azimuth, elevation), axis=-2)
    return value, np.where(valid[..., None, None], jacobian, 0.0), valid


def observe(points, model: Model):
    """Map world positions into the sensor's measurement frame."""
    value, _, valid = spherical(np.asarray(points) - model.sensor_position)
    if not np.all(valid):
        raise ValueError("Bearing is undefined on the sensor's vertical axis")
    value[..., 1] = wrap(value[..., 1] - model.sensor_yaw)
    return value


def cartesian(observations, model: Model):
    """Invert range-bearing observations into world positions."""
    z = np.asarray(observations, dtype=float)
    if not z.ndim or z.shape[-1] != model.dimensions:
        raise ValueError("Observation width must match the model dimensions")
    r = z[..., 0]
    bearing = z[..., 1] + model.sensor_yaw
    if model.dimensions == 2:
        offset = np.stack((r * np.cos(bearing), r * np.sin(bearing)), axis=-1)
    else:
        h = r * np.cos(z[..., 2])
        offset = np.stack(
            (h * np.cos(bearing), h * np.sin(bearing), r * np.sin(z[..., 2])), axis=-1
        )
    return offset + model.sensor_position
