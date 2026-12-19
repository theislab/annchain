"""Small plans for exercising individual AnnData steps through the public API."""

from annchain_core import Plan


def run_step(step, value, **params):
    """Run a step with one input or collection and return its named results."""
    (name,) = step.input_names
    if name in step.collections:
        objects = value
        binding = {key: key for key in value}
    else:
        objects = {name: value}
        binding = name
    spec = {"step": step, "inputs": {name: binding}, **params}
    return Plan(objects, [spec], returns=dict.fromkeys([*step.outputs, *step.writes])).run()
