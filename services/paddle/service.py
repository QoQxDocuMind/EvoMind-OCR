"""Launch the Paddle service inside its isolated locked environment."""

from importlib import import_module


def main() -> None:
    """Load the sibling worker under an importable name for spawned processes."""
    worker = (
        import_module(".worker", __package__)
        if __package__
        else import_module("worker")
    )
    worker.main()


if __name__ == "__main__":
    main()
