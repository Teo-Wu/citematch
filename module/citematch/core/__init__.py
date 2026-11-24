"""Shared vocabulary and configuration used by every other package.

This package holds the identifier types, exceptions, enumerations and
frozen records that flow between the stages, and the typed pipeline
configuration. It imports nothing else from citematch, so that every
other package can depend on it without creating cycles.
"""
