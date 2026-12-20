# Minimal stub of mmengine.dist, used only by the PyTorch reference tests
# under tests/ (TODO.md P0.1): the HyperSIGMA model files import
# get_dist_info, but the OpenMMLab stack is never installed here.
# The real mmengine returns (rank, world_size); single-process CPU runs
# always see rank 0 of 1.


def get_dist_info():
    return 0, 1