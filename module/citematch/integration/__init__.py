"""The boundary to the surrounding unarXive pipeline.

citematch replaces only one step of a larger pipeline, the one that links
the bibliography entries of unarXive papers to OpenAlex works. This package
holds the two adapters at the edge of that step. ``prep`` reads unarXive's
bibliography entries in and turns them into the entries that the rest of
citematch consumes. ``export`` takes the matched works and writes them back
into a copy of the input chunk, in the form that unarXive stores, the ``ids``
dictionary of each bibliography entry. Everything between the two adapters knows nothing
about unarXive's own formats. The package depends only on the core and
storage packages.
"""
