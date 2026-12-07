"""Approved threshold versions.

This table mirrors colaba.health's `oralcare_threshold_versions`. The caller
names a version; the service never accepts a free number (D65). A photo is
flagged when its score is at or above the version's value.

Adding or changing a version is a new service release (bump SERVICE_VERSION in
config.py), a new image, a new git tag and a new source zip.
"""

from __future__ import annotations

from types import MappingProxyType

APPROVED_THRESHOLDS: MappingProxyType[str, float] = MappingProxyType(
    {
        # v1: PM decision of 2 Dec 2026 (D65), OC-3 offline trial.
        "v1": 0.6245,
    }
)


class UnknownThresholdVersion(KeyError):
    pass


def resolve(version: str) -> float:
    try:
        return APPROVED_THRESHOLDS[version]
    except KeyError:
        raise UnknownThresholdVersion(version) from None
