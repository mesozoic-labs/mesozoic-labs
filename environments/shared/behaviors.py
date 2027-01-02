"""The default behavior chain, independent of the body, controls and success tests.

Keep this module dependency-free for the notebook, dispatch form and launchers.
A model with a different graph can use explicit stage-manifest entries instead.
"""

STANDARD_BEHAVIORS = ("hold", "recover", "locomote", "follow_direction")


def predecessor(behavior: str) -> str | None:
    """The immediate prerequisite in the standard chain. Unknown names are errors."""
    index = STANDARD_BEHAVIORS.index(behavior)
    return STANDARD_BEHAVIORS[index - 1] if index else None
