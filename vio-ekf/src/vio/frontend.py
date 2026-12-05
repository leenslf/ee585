"""Front end for the `detected` measurement source.

Finds the known landmarks in CARLA RGB images and outputs (t, landmark_id, u, v)
to landmarks0/data.csv.

Open design choices (decide in docs/notes/):
- detection method (colour/shape heuristics, template matching, or a detector)
- data association to map ids (predicted projection + nearest neighbour / gating)
- validation against instance segmentation and depth (evaluation only, never filter input)

TODO: implement.
"""
