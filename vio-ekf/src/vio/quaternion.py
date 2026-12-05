"""Quaternion and rotation math (Hamilton convention, [w, x, y, z], q maps body -> world).

Planned contents (Solà 2017, Sec. 2-4):
- skew(v): 3x3 skew-symmetric matrix, skew(a) @ b == cross(a, b)
- quaternion product, conjugate, normalize
- quat <-> rotation matrix, quat <-> rotation vector (Exp / Log maps)
- small-angle quaternion from a rotation vector (used in error injection)
- conversions to/from scipy Rotation (scipy uses [x, y, z, w]: convert explicitly)
- CARLA (left-handed, degrees) <-> our right-handed frame; see docs/conventions.md

TODO: implement; unit tests in tests/test_quaternion.py.
"""
