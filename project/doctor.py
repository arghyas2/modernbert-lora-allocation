"""Check the GPU allocation before expensive work (report §§3.4 and 6).

Run directly or through run.sh before the pilot and training suite. Read
the visible device through PyTorch, show runtime.hardware and the paths
from common, then fail early if the allocation misses the study's target.
This command prints diagnostics and produces no experiment records.
"""
import json
import torch
from .common import DATA,OUTPUT
from .runtime import hardware

def main():
    """Print environment details and check the first visible CUDA device.

    Raises:
        AssertionError: CUDA or BF16 is unavailable, or the device name or
            memory falls outside the expected A100 40 GB allocation.
    """
    print(json.dumps(hardware(),indent=2))
    print('Data:',DATA,'\nOutputs:',OUTPUT)
    assert torch.cuda.is_available(), 'No CUDA GPU visible. Run inside your allocated NYU A100 GPU session.'
    assert torch.cuda.is_bf16_supported(), 'The allocated GPU must support BF16.'
    props=torch.cuda.get_device_properties(0)
    # Capacity is reported in bytes. Divide by 2^30 for GiB and allow
    # a range around the nominal size. A different memory tier could
    # change the pilot's batch choice and the interpretation of §4.4.
    assert 'A100' in props.name and 35 < props.total_memory/2**30 < 45, 'This protocol targets an A100 40 GB. Check the allocated GPU.'
    print('A100 40 GB environment checks passed.')

if __name__=='__main__':
    main()
