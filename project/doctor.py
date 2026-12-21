"""Print actionable allocation/environment information before GPU work."""
import json
import torch
from .common import DATA,OUTPUT
from .runtime import hardware

def main():
    print(json.dumps(hardware(),indent=2))
    print('Data:',DATA,'\nOutputs:',OUTPUT)
    assert torch.cuda.is_available(), 'No CUDA GPU visible. Run inside your allocated NYU A100 GPU session.'
    assert torch.cuda.is_bf16_supported(), 'The allocated GPU must support BF16.'
    props=torch.cuda.get_device_properties(0)
    assert 'A100' in props.name and 35 < props.total_memory/2**30 < 45, 'This protocol targets an A100 40 GB. Check the allocated GPU.'
    print('A100 40 GB environment checks passed.')

if __name__=='__main__':
    main()
