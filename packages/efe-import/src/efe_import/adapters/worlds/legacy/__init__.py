"""Migrated probe-only world exporters.

These modules execute in their pinned probe environments and are not imported
by the contract/render path.  They are kept here so the import project owns
world construction while the consumer repository keeps only runtime code.
"""
