"""Rotation math (Hamilton convention, [w, x, y, z], q maps body -> world).

The filter state holds only the heading psi; quaternions are used for the 3D ground
truth on disk and for frame conversion.

Planned contents:
- wrap_angle(a): wrap to (-pi, pi]
- yaw_from_quat(q): heading psi of q_WB (atan2(R[1,0], R[0,0]))
- rot_z(psi): 3x3 rotation about world z (lifts the planar pose to 3D)
- quat <-> rotation matrix, quaternion product (Solà 2017, Sec. 2-3)
- conversions to/from scipy Rotation (scipy uses [x, y, z, w]: convert explicitly)
- CARLA (left-handed, degrees) <-> our right-handed frame; see docs/conventions.md

TODO: implement; unit tests in tests/test_quaternion.py.
"""
