import capnp, glob, os, sys, numpy as np
schema = capnp.load(sys.argv[1])
for path in sorted(glob.glob(os.path.join(sys.argv[2], "*", "roi_neighbors", "*0.01*.cvx"))):
    with open(path, "rb") as f:
        vg = schema.Voxelgrid.read(f, traversal_limit_in_words=2**32)
    data = np.asarray(vg.labels, dtype=np.uint8).reshape(tuple(vg.shape)).transpose(2, 1, 0)
    name = os.path.basename(os.path.dirname(os.path.dirname(path)))
    np.savez_compressed(os.path.join(sys.argv[3], name + ".npz"), voxels=data)
    print(name, data.shape, {int(k): int(v) for k, v in zip(*np.unique(data, return_counts=True))})
