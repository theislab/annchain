# Reviews

- A step leaves checks of its inputs to the library it calls; it checks only what that library gets wrong or reports badly, such as IO (paths, formats, lazy or backed reads) and errors that would otherwise be cryptic.
- Each step spells out its `reads` and `writes` in its own `@step(...)`, even when steps share them: what a step touches is read from its signature, not from a constant elsewhere.
