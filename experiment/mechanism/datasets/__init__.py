"""Dataset specifications: one module per dataset, no mechanism code.

Each module declares `CSV` and `COLUMNS`, and `data.load` turns the pair into
`(records, Schema)`.  Adding a dataset is adding a file here.

These live inside `mechanism/` because they read the real data, which is the
line the privacy boundary draws.  They spend no budget: a schema and a policy
are public by construction -- what costs budget is measuring the data through
them.
"""
