"""Run the neuralbench CLI on CPU, without modifying the harness.

MPS lacks attention dropout, which NeuralBench leaves on in frozen backbones during probe
training, so CBraMod fails on Apple GPUs. Hiding MPS from Lightning makes "auto" pick the CPU.

Usage: uv run python scripts/neuralbench_cpu.py eeg sleep_stage -m cbramod --debug
"""

from lightning.fabric.accelerators.mps import MPSAccelerator as FabricMPS
from lightning.pytorch.accelerators.mps import MPSAccelerator as PytorchMPS
from neuralbench import run_benchmark_cli

for accelerator in (FabricMPS, PytorchMPS):
    accelerator.is_available = staticmethod(lambda: False)

if __name__ == "__main__":
    run_benchmark_cli()
