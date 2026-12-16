"""NEURAL PLAYGROUND — Desktop entrypoint."""

from __future__ import annotations

import sys

from core.application import NeuralPlaygroundApp


def main() -> int:
    """Launch the NEURAL PLAYGROUND desktop simulation."""
    app = NeuralPlaygroundApp()
    if "--studio" in sys.argv[1:]:
        app.open_neural_evolution_studio(auto_start_fresh=True)
    elif "--dnn" in sys.argv[1:]:
        app.open_deep_nn_lab()
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
